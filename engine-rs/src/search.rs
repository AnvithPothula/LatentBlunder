//! Looking ahead: iterative deepening over a principal variation search.
//!
//! Scores are for the side to move. A mate found `n` half-moves away is
//! `MATE - n`.

use std::time::Instant;

use crate::bitboard::{Square, squares};
use crate::eval::{evaluate, in_stockfish_units, is_dead_draw, worth};
use crate::movegen::{MoveList, legal_moves};
use crate::position::{Color, Move, Piece, Position, Undo};

pub const MATE: i32 = 30_000;
/// Any score beyond this is a mate.
pub const MATE_FOUND: i32 = MATE - 1_000;
const INFINITE: i32 = MATE + 1;
const MAX_PLY: usize = 100;

/// When to stop. The first depth always finishes, so there is always a move.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub depth: u32,
    pub nodes: u64,
    pub deadline: Option<Instant>,
}

impl Limits {
    pub fn depth(depth: u32) -> Limits {
        Limits { depth, nodes: u64::MAX, deadline: None }
    }
}

/// The deepest finished search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// Stockfish's centipawns, or a mate.
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    /// Best play for both sides. Empty only if the game is already over.
    pub line: Vec<Move>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Bound {
    #[default]
    None,
    Exact,
    AtLeast,
    AtMost,
}

/// What an earlier look at a position found.
#[derive(Clone, Copy, Default)]
struct Entry {
    hash: u64,
    best: Move,
    score: i16,
    depth: i8,
    bound: Bound,
}

pub struct Searcher {
    position: Position,
    /// One slot per hash remainder; the newest search wins it.
    table: Vec<Entry>,
    killers: [[Move; 2]; MAX_PLY + 1],
    /// How often each quiet move, by side and squares, refuted something.
    history: Vec<[[i32; 64]; 64]>,
    /// Hashes of the positions before this one, to spot repetitions.
    played: Vec<u64>,
    /// The best line from each ply.
    lines: Vec<Vec<Move>>,
    limits: Limits,
    nodes: u64,
    /// A first depth is done, so the limits apply.
    may_stop: bool,
    stopped: bool,
}

const MAX_HISTORY: i32 = 16_000;
const TABLE_MOVE: i32 = 1_000_000;
const GOOD_CAPTURE: i32 = 500_000;
const KILLER: i32 = 400_000;
const BAD_CAPTURE: i32 = -500_000;

impl Searcher {
    /// `megabytes` of memory for positions already seen.
    pub fn new(megabytes: usize) -> Searcher {
        let slots = (megabytes << 20) / size_of::<Entry>();
        // A power of two, so that masking the hash picks a slot.
        let slots = (slots / 2 + 1).next_power_of_two();
        Searcher {
            position: Position::from_fen(Position::START).expect("the start position is valid"),
            table: vec![Entry::default(); slots],
            killers: [[Move::default(); 2]; MAX_PLY + 1],
            history: vec![[[0; 64]; 64]; 2],
            played: Vec::new(),
            lines: vec![Vec::new(); MAX_PLY + 2],
            limits: Limits::depth(1),
            nodes: 0,
            may_stop: false,
            stopped: false,
        }
    }

    /// Forgets everything, so that the next search depends only on its position.
    pub fn clear(&mut self) {
        self.table.fill(Entry::default());
        self.history.fill([[0; 64]; 64]);
    }

    /// Searches `position`. `before` holds the hashes of the game's earlier
    /// positions, oldest first. `each_depth` sees every depth as it finishes.
    pub fn search(
        &mut self,
        position: &Position,
        before: &[u64],
        limits: Limits,
        mut each_depth: impl FnMut(&Report),
    ) -> Report {
        self.position = position.clone();
        self.played = before.to_vec();
        self.killers = [[Move::default(); 2]; MAX_PLY + 1];
        self.limits = limits;
        self.nodes = 0;
        self.may_stop = false;
        self.stopped = false;
        self.lines[0].clear();
        let mut best = Report { score: 0, depth: 0, nodes: 0, line: Vec::new() };
        for depth in 1..=limits.depth.clamp(1, MAX_PLY as u32 / 2) {
            let score = self.look(depth as i32, 0, -INFINITE, INFINITE, false);
            if self.stopped {
                break;
            }
            let mate = score.abs() > MATE_FOUND;
            let score = if mate { score } else { in_stockfish_units(score) };
            best = Report { score, depth, nodes: self.nodes, line: self.lines[0].clone() };
            each_depth(&best);
            self.may_stop = true;
            // Nothing deeper can beat a mate this near, or change a finished game.
            if best.line.is_empty() || MATE - score.abs() <= depth as i32 {
                break;
            }
        }
        best.nodes = self.nodes;
        best
    }

    fn make(&mut self, played: Move) -> Undo {
        self.played.push(self.position.hash());
        self.position.make(played)
    }

    fn unmake(&mut self, played: Move, undo: Undo) {
        self.position.unmake(played, undo);
        self.played.pop();
    }

    /// Seen before since the last capture or pawn move. Once is enough inside a
    /// search: whoever wanted to repeat can do it again.
    fn repeated(&self) -> bool {
        let hash = self.position.hash();
        let reversible = self.position.halfmove_clock() as usize;
        self.played.iter().rev().take(reversible).skip(1).step_by(2).any(|&seen| seen == hash)
    }

    fn out_of_time(&mut self) -> bool {
        let late = || self.limits.deadline.is_some_and(|deadline| Instant::now() >= deadline);
        self.stopped |= self.may_stop
            && (self.nodes >= self.limits.nodes || self.nodes.is_multiple_of(1024) && late());
        self.stopped
    }

    /// The score of the current position, exact between `alpha` and `beta` and a
    /// bound outside them.
    fn look(&mut self, mut depth: i32, ply: usize, mut alpha: i32, beta: i32, passed: bool) -> i32 {
        if self.out_of_time() {
            return 0;
        }
        let in_check = self.position.in_check();
        if in_check && ply > 0 {
            depth += 1;
        }
        if depth <= 0 || ply >= MAX_PLY {
            return self.settle(ply, alpha, beta);
        }
        self.nodes += 1;
        if ply > 0 {
            if self.repeated() || is_dead_draw(&self.position) {
                self.lines[ply].clear();
                return 0;
            }
            // A mate already found nearer than this cannot be improved here.
            let nearest = MATE - ply as i32;
            if alpha >= nearest - 1 || beta <= -nearest {
                self.lines[ply].clear();
                return alpha.max(-nearest).min(nearest - 1);
            }
        }

        let on_main_line = beta - alpha > 1;
        let hash = self.position.hash();
        let slot = hash as usize & (self.table.len() - 1);
        let known = Some(self.table[slot]).filter(|entry| entry.hash == hash && ply > 0);
        if let Some(entry) = known.filter(|entry| !on_main_line && entry.depth as i32 >= depth) {
            let score = from_table(entry.score, ply);
            let decides = match entry.bound {
                Bound::Exact => true,
                Bound::AtLeast => score >= beta,
                Bound::AtMost => score <= alpha,
                Bound::None => false,
            };
            // Near the fifty-move limit the same board can have another result.
            if decides && self.position.halfmove_clock() < 80 {
                return score;
            }
        }

        // Side lines may be cut short on what the position looks worth now.
        let may_cut = !on_main_line && !in_check && beta.abs() < MATE_FOUND;
        let standing = if may_cut { evaluate(&self.position) } else { 0 };
        if may_cut && depth <= 4 && standing - 90 * depth >= beta {
            return standing; // Too far ahead to lose it all in so few moves.
        }
        // If passing still leaves us winning, a real move will too. Not true in
        // zugzwang, which needs a side with only pawns.
        if may_cut && !passed && depth >= 3 && self.has_pieces() && standing >= beta {
            self.played.push(hash);
            let undo = self.position.pass();
            let score = -self.look(depth - 3 - depth / 5, ply + 1, -beta, -beta + 1, true);
            self.position.unpass(undo);
            self.played.pop();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                return beta;
            }
        }

        let moves = legal_moves(&self.position);
        if moves.is_empty() {
            self.lines[ply].clear();
            return if in_check { ply as i32 - MATE } else { 0 };
        }
        if ply > 0 && self.position.halfmove_clock() >= 100 {
            self.lines[ply].clear();
            return 0;
        }

        let first = known.map_or_else(
            || if ply == 0 { self.lines[0].first().copied() } else { None },
            |entry| Some(entry.best),
        );
        let mut order = self.order(&moves, first.unwrap_or_default(), ply);
        let side = self.position.side() as usize;
        let (floor, mut best, mut best_move) = (alpha, -INFINITE, moves[0]);
        for index in 0..moves.len() {
            let (played, rank) = next_best(&mut order, index);
            let quiet = !self.is_tactical(played);
            // Near the end of a side line, a quiet move cannot win back this
            // much, and one ranked this low is rarely the answer.
            let hopeless = standing + 120 * depth <= alpha || index as i32 > 3 + depth * depth;
            let undo = self.make(played);
            let checks = self.position.in_check();
            if hopeless && may_cut && quiet && !checks && depth <= 4 && best > -MATE_FOUND {
                self.unmake(played, undo);
                continue;
            }
            let mut score = alpha + 1;
            if index > 0 {
                // Later moves are probably worse: look less far, and only ask
                // whether they beat the best one.
                let late = index >= 3 && depth >= 3 && !in_check && rank < KILLER - 1;
                let less = if late && quiet && !checks {
                    // Grows with both the depth left and the moves already tried.
                    1 + ((depth as f32).ln() * (index as f32).ln() / 2.5) as i32
                } else {
                    0
                };
                score = -self.look(depth - 1 - less, ply + 1, -alpha - 1, -alpha, false);
                if less > 0 && score > alpha {
                    score = -self.look(depth - 1, ply + 1, -alpha - 1, -alpha, false);
                }
            }
            if index == 0 || on_main_line && score > alpha {
                score = -self.look(depth - 1, ply + 1, -beta, -alpha, false);
            }
            self.unmake(played, undo);
            if self.stopped {
                return 0;
            }
            if score > best {
                (best, best_move) = (score, played);
            }
            if score > alpha {
                alpha = score;
                if on_main_line {
                    let (above, below) = self.lines.split_at_mut(ply + 1);
                    above[ply].clear();
                    above[ply].push(played);
                    above[ply].extend_from_slice(&below[0]);
                }
            }
            if alpha >= beta {
                if quiet {
                    self.reward(played, &order[..index], side, depth, ply);
                }
                break;
            }
        }

        let bound = if best >= beta {
            Bound::AtLeast
        } else if best > floor {
            Bound::Exact
        } else {
            Bound::AtMost
        };
        let score = to_table(best, ply);
        self.table[slot] = Entry { hash, best: best_move, score, depth: depth as i8, bound };
        best
    }

    /// Plays out captures until the position is quiet enough to evaluate.
    fn settle(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;
        self.lines[ply].clear();
        if self.repeated() || is_dead_draw(&self.position) {
            return 0;
        }
        if ply >= MAX_PLY {
            return evaluate(&self.position);
        }
        let in_check = self.position.in_check();
        let moves = legal_moves(&self.position);
        if moves.is_empty() {
            return if in_check { ply as i32 - MATE } else { 0 };
        }
        if self.position.halfmove_clock() >= 100 {
            return 0;
        }
        // Nobody has to capture, unless in check, where standing still is no option.
        let mut best = if in_check { ply as i32 - MATE } else { evaluate(&self.position) };
        if best >= beta {
            return best;
        }
        let standing = best;
        alpha = alpha.max(best);
        let mut order = self.order(&moves, Move::default(), ply);
        for index in 0..moves.len() {
            let (played, rank) = next_best(&mut order, index);
            if !in_check {
                if rank < GOOD_CAPTURE {
                    break; // Only quiet moves and losing captures are left.
                }
                let taken = self.position.piece_at(played.to()).map_or(100, worth);
                if played.promoted_to().is_none() && standing + taken + 200 <= alpha {
                    continue; // Even winning this piece for free is not enough.
                }
            }
            let undo = self.make(played);
            let score = -self.settle(ply + 1, -beta, -alpha);
            self.unmake(played, undo);
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        best
    }

    fn has_pieces(&self) -> bool {
        let position = &self.position;
        let simple = position.pieces(Piece::Pawn) | position.pieces(Piece::King);
        position.color(position.side()) & !simple != 0
    }

    fn is_tactical(&self, played: Move) -> bool {
        self.position.piece_at(played.to()).is_some()
            || played.is_en_passant()
            || played.promoted_to().is_some()
    }

    /// Ranks moves so that the likely best are tried first.
    fn order(&self, moves: &MoveList, first: Move, ply: usize) -> Vec<(Move, i32)> {
        let side = self.position.side() as usize;
        let rank = |played: Move| {
            if played == first {
                return TABLE_MOVE;
            }
            if self.is_tactical(played) {
                let gain = exchange(&self.position, played);
                let taken = self.position.piece_at(played.to()).map_or(0, worth);
                let under = played.promoted_to().is_some_and(|piece| piece != Piece::Queen);
                let group = if gain >= 0 && !under { GOOD_CAPTURE } else { BAD_CAPTURE };
                return group + taken + gain / 16;
            }
            match self.killers[ply].iter().position(|&killer| killer == played) {
                Some(index) => KILLER - index as i32,
                None => self.history[side][played.from()][played.to()],
            }
        };
        moves.iter().map(|&played| (played, rank(played))).collect()
    }

    /// Remembers a quiet move that refuted the last one, and that the `tried`
    /// ones before it did not.
    fn reward(&mut self, played: Move, tried: &[(Move, i32)], side: usize, depth: i32, ply: usize) {
        if self.killers[ply][0] != played {
            self.killers[ply] = [played, self.killers[ply][0]];
        }
        let bonus = (depth * depth).min(400);
        let quiet = tried.iter().filter(|(before, _)| !self.is_tactical(*before));
        let changes: Vec<(Move, i32)> =
            quiet.map(|&(before, _)| (before, -bonus)).chain([(played, bonus)]).collect();
        for (changed, by) in changes {
            // Shrinks towards the limit, so old results fade.
            let entry = &mut self.history[side][changed.from()][changed.to()];
            *entry += by - *entry * by.abs() / MAX_HISTORY;
        }
    }
}

/// Swaps the best remaining move into place `index`.
fn next_best(order: &mut [(Move, i32)], index: usize) -> (Move, i32) {
    let best = (index..order.len()).max_by_key(|&at| (order[at].1, order.len() - at));
    order.swap(index, best.expect("index is within the moves"));
    order[index]
}

/// Mates are stored as the distance from the position, not from the root.
fn to_table(score: i32, ply: usize) -> i16 {
    let away = if score.abs() < MATE_FOUND { 0 } else { ply as i32 * score.signum() };
    (score + away) as i16
}

fn from_table(score: i16, ply: usize) -> i32 {
    let score = score as i32;
    let away = if score.abs() < MATE_FOUND { 0 } else { ply as i32 * score.signum() };
    score - away
}

/// Material won or lost if both sides keep capturing on the square of this
/// move, cheapest piece first, each stopping when it pays.
pub fn exchange(position: &Position, played: Move) -> i32 {
    let target: Square = played.to();
    let mut occupied = position.occupied() ^ 1 << played.from();
    let mut standing = position.piece_at(played.from()).expect("a move starts on a piece");
    let mut gains = [0; 33];
    gains[0] = position.piece_at(target).map_or(0, worth);
    if played.is_en_passant() {
        gains[0] = worth(Piece::Pawn);
        occupied ^= 1 << (played.from() / 8 * 8 + target % 8);
    }
    if let Some(piece) = played.promoted_to() {
        gains[0] += worth(piece) - worth(Piece::Pawn);
        standing = piece;
    }
    let (mut side, mut last): (Color, usize) = (!position.side(), 0);
    loop {
        let attackers = position.attackers(target, occupied) & occupied;
        let ours = attackers & position.color(side);
        let next = Piece::ALL.iter().find(|&&piece| ours & position.pieces(piece) != 0);
        let Some(&piece) = next else { break };
        if piece == Piece::King && attackers & position.color(!side) != 0 {
            break; // The king may not walk into the next capture.
        }
        last += 1;
        gains[last] = worth(standing) - gains[last - 1];
        standing = piece;
        occupied ^= 1 << squares(ours & position.pieces(piece)).next().expect("one was found");
        side = !side;
    }
    for at in (1..=last).rev() {
        gains[at - 1] = -gains[at].max(-gains[at - 1]);
    }
    gains[0]
}
