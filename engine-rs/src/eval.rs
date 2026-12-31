//! Static evaluation, written by hand: what a position is worth without looking
//! ahead, in centipawns for the side to move.
//!
//! Every term has a middlegame and an endgame value, blended by the pieces left.

use std::ops::{Add, AddAssign, Mul, Sub};

use crate::bitboard::{
    Bitboard, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, Square, bishop_attacks, rook_attacks,
    squares,
};
use crate::position::{Color, Piece, Position};

/// A middlegame and an endgame value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Score(i32, i32);

impl Add for Score {
    type Output = Score;
    fn add(self, other: Score) -> Score {
        Score(self.0 + other.0, self.1 + other.1)
    }
}
impl Sub for Score {
    type Output = Score;
    fn sub(self, other: Score) -> Score {
        Score(self.0 - other.0, self.1 - other.1)
    }
}
impl Mul<i32> for Score {
    type Output = Score;
    fn mul(self, times: i32) -> Score {
        Score(self.0 * times, self.1 * times)
    }
}
impl AddAssign for Score {
    fn add_assign(&mut self, other: Score) {
        *self = *self + other;
    }
}

const MATERIAL: [Score; 6] = [
    Score(85, 110),
    Score(325, 300),
    Score(340, 320),
    Score(480, 540),
    Score(980, 980),
    Score(0, 0),
];
const BISHOP_PAIR: Score = Score(25, 45);

/// One square of movement is worth this much, counted from an average piece's.
const MOBILITY: [(Score, i32); 6] = [
    (Score(0, 0), 0),
    (Score(5, 5), 4),
    (Score(5, 5), 6),
    (Score(2, 4), 7),
    (Score(1, 2), 13),
    (Score(0, 0), 0),
];

const DOUBLED: Score = Score(-8, -18);
const ISOLATED: Score = Score(-12, -12);
/// By how far the pawn has come.
const PASSED: [Score; 8] = [
    Score(0, 0),
    Score(0, 10),
    Score(5, 18),
    Score(12, 38),
    Score(30, 70),
    Score(60, 120),
    Score(100, 190),
    Score(0, 0),
];
const ROOK_ON_OPEN_FILE: Score = Score(24, 10);
const ROOK_ON_HALF_OPEN_FILE: Score = Score(12, 6);

/// For each file beside the king without a pawn just in front of it, and again
/// if the enemy has none there either.
const NO_SHIELD: Score = Score(-18, 0);
/// Danger of each attacked square beside the king, by attacker. It is squared,
/// because attackers multiply each other's threats.
const ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 4, 0];
const MAX_KING_DANGER: i32 = 350;

const TEMPO: i32 = 12;

/// Pieces left, by weight: 24 at the start, 0 with only kings and pawns.
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const FULL_PHASE: i32 = 24;

const FILE_A: Bitboard = 0x0101_0101_0101_0101;

/// The squares a passed pawn needs clear of enemy pawns, by colour.
static PASSED_MASKS: [[Bitboard; 64]; 2] = {
    let mut masks = [[0; 64]; 2];
    let mut square = 0;
    while square < 64 {
        let (file, rank) = (square % 8, square / 8);
        let mut files = FILE_A << file;
        if file > 0 {
            files |= FILE_A << (file - 1);
        }
        if file < 7 {
            files |= FILE_A << (file + 1);
        }
        let above = if rank == 7 { 0 } else { !0 << (8 * (rank + 1)) };
        masks[0][square] = files & above;
        masks[1][square] = files & ((1 << (8 * rank)) - 1);
        square += 1;
    }
    masks
};

/// What standing on each square adds, for White.
static PLACEMENT: [[Score; 64]; 6] = {
    let mut table = [[Score(0, 0); 64]; 6];
    let mut square = 0;
    while square < 64 {
        let (file, rank) = (square % 8, square / 8);
        // 0 at the edge, 3 in the middle.
        let inward = if file < 4 { file as i32 } else { 7 - file as i32 };
        let central = inward + if rank < 4 { rank as i32 } else { 7 - rank as i32 };
        let seventh = if rank == 6 { 15 } else { 0 };
        let home = if rank == 0 { 8 } else { 0 };

        let advance = [0, 0, 2, 6, 14, 30, 50, 0][rank];
        let center = [0, -8, 4, 18, 22, 10, 0, 0][rank];
        let center = if inward == 3 { center } else { center * inward / 6 };
        table[0][square] = Score(advance + center, [0, 0, 4, 12, 26, 48, 80, 0][rank]);
        table[1][square] = Score(8 * central - 28 - home, 6 * central - 20);
        table[2][square] = Score(4 * central - 10 - home, 3 * central - 9);
        table[3][square] = Score(3 * inward - 4 + seventh, seventh);
        table[4][square] = Score(central - 3, 4 * central - 12);
        let shelter =
            if rank == 0 { [20, 30, 12, -10, 0, -10, 35, 20][file] } else { -20 * rank as i32 };
        table[5][square] = Score(if shelter < -80 { -80 } else { shelter }, 10 * central - 30);
        square += 1;
    }
    table
};

/// Roughly what a piece is worth, for weighing captures.
pub fn worth(piece: Piece) -> i32 {
    [100, 320, 330, 500, 975, 20_000][piece as usize]
}

/// `evaluate`'s units in Stockfish's centipawns, which the bot's limits are
/// written in. Fitted to Stockfish at depth 15 on 40 human games: 1.55 at depth
/// 6. On 20 other games it cut the average difference from 128 to 109.
pub fn in_stockfish_units(score: i32) -> i32 {
    score * 8 / 5
}

/// Neither side has enough left to give mate, whatever happens.
pub fn is_dead_draw(position: &Position) -> bool {
    let minors = position.pieces(Piece::Knight) | position.pieces(Piece::Bishop);
    position.occupied() & !minors == position.pieces(Piece::King) && minors.count_ones() <= 1
}

/// Centipawns, positive if the side to move is better.
pub fn evaluate(position: &Position) -> i32 {
    let us = position.side();
    let total = one_side(position, us) - one_side(position, !us);
    let phase: i32 = Piece::ALL
        .iter()
        .map(|&piece| PHASE[piece as usize] * position.pieces(piece).count_ones() as i32)
        .sum();
    let phase = phase.min(FULL_PHASE); // Promotions can pass the starting total.
    let blended = (total.0 * phase + total.1 * (FULL_PHASE - phase)) / FULL_PHASE;
    let ahead = if blended > 0 { us } else { !us };
    blended / if hard_to_win(position, ahead) { 8 } else { 1 } + TEMPO
}

/// Without pawns, a side needs about a rook more than its opponent to win.
fn hard_to_win(position: &Position, ahead: Color) -> bool {
    let material = |color: Color| -> i32 {
        Piece::ALL[1..5]
            .iter()
            .map(|&piece| worth(piece) * position.of(color, piece).count_ones() as i32)
            .sum()
    };
    position.of(ahead, Piece::Pawn) == 0
        && material(ahead) - material(!ahead) < worth(Piece::Rook) - 50
}

fn one_side(position: &Position, us: Color) -> Score {
    let (own, occupied) = (position.color(us), position.occupied());
    let (pawns, enemy_pawns) = (position.of(us, Piece::Pawn), position.of(!us, Piece::Pawn));
    let enemy_king = position.king(!us);
    let beside_king = KING_ATTACKS[enemy_king] | 1 << enemy_king;
    let guarded =
        squares(enemy_pawns).fold(0, |covered, pawn| covered | PAWN_ATTACKS[!us as usize][pawn]);

    let mut total = Score::default();
    let (mut attackers, mut danger) = (0, 0);
    for piece in Piece::ALL {
        for square in squares(position.of(us, piece)) {
            let relative = if us == Color::White { square } else { square ^ 56 };
            total += MATERIAL[piece as usize] + PLACEMENT[piece as usize][relative];
            let reach = match piece {
                Piece::Pawn => {
                    total += pawn_structure(position, us, square, relative / 8);
                    continue;
                }
                Piece::Knight => KNIGHT_ATTACKS[square],
                Piece::Bishop => bishop_attacks(square, occupied),
                Piece::Rook => {
                    total += rook_file(square, pawns, enemy_pawns);
                    rook_attacks(square, occupied)
                }
                Piece::Queen => bishop_attacks(square, occupied) | rook_attacks(square, occupied),
                Piece::King => {
                    total += shield(us, square, pawns, enemy_pawns);
                    continue;
                }
            };
            let (each, average) = MOBILITY[piece as usize];
            let free = (reach & !own & !guarded).count_ones() as i32;
            total += each * (free - average);
            let hits = (reach & beside_king).count_ones() as i32;
            attackers += (hits > 0) as i32;
            danger += ATTACK_WEIGHT[piece as usize] * hits;
        }
    }
    if position.of(us, Piece::Bishop).count_ones() > 1 {
        total += BISHOP_PAIR;
    }
    if attackers > 1 {
        total += Score((danger * danger / 3).min(MAX_KING_DANGER), 0);
    }
    if position.color(!us).count_ones() == 1 {
        total += Score(0, drive_to_edge(position.king(us), enemy_king));
    }
    total
}

fn pawn_structure(position: &Position, us: Color, square: Square, rank: usize) -> Score {
    let pawns = position.of(us, Piece::Pawn);
    let ahead = PASSED_MASKS[us as usize][square];
    let file = FILE_A << (square % 8);
    let mut total = Score::default();
    let doubled = ahead & file & pawns != 0;
    if doubled {
        total += DOUBLED;
    }
    let beside = PASSED_MASKS[0][square % 8] | PASSED_MASKS[1][56 + square % 8];
    if beside & !file & pawns == 0 {
        total += ISOLATED;
    }
    if !doubled && ahead & position.of(!us, Piece::Pawn) == 0 {
        let next = if us == Color::White { square + 8 } else { square - 8 };
        let blocked = position.color(!us) >> next & 1 != 0;
        let Score(middle, end) = PASSED[rank];
        total += if blocked { Score(middle / 2, end / 2) } else { Score(middle, end) };
    }
    total
}

fn rook_file(square: Square, pawns: Bitboard, enemy_pawns: Bitboard) -> Score {
    let file = FILE_A << (square % 8);
    match (file & pawns, file & enemy_pawns) {
        (0, 0) => ROOK_ON_OPEN_FILE,
        (0, _) => ROOK_ON_HALF_OPEN_FILE,
        _ => Score::default(),
    }
}

fn shield(us: Color, king: Square, pawns: Bitboard, enemy_pawns: Bitboard) -> Score {
    let file = king % 8;
    // A pawn shelters its king from up to two ranks ahead, not from further.
    let ring = KING_ATTACKS[king];
    let near = ring | if us == Color::White { ring << 8 } else { ring >> 8 };
    let missing = (file.saturating_sub(1)..=(file + 1).min(7))
        .map(|file| FILE_A << file)
        .filter(|file| file & near & pawns == 0)
        .map(|file| 1 + (file & enemy_pawns == 0) as i32)
        .sum();
    NO_SHIELD * missing
}

/// Against a bare king: push it to the edge and bring ours closer.
fn drive_to_edge(king: Square, bare: Square) -> i32 {
    let (file, rank) = ((bare % 8) as i32, (bare / 8) as i32);
    let from_center = (3 - file).max(file - 4) + (3 - rank).max(rank - 4);
    let apart = (king % 8).abs_diff(bare % 8) + (king / 8).abs_diff(bare / 8);
    12 * from_center + 5 * (14 - apart as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(fen: &str) -> i32 {
        evaluate(&Position::from_fen(fen).unwrap())
    }

    #[test]
    fn the_start_is_level_apart_from_the_move() {
        assert_eq!(score(Position::START), TEMPO);
    }

    #[test]
    fn each_term_points_the_right_way() {
        let better_than = |good: &str, bad: &str| {
            assert!(score(good) > score(bad), "{good} ({}) {bad} ({})", score(good), score(bad));
        };
        // Passed beats blocked by an enemy pawn; connected beats doubled.
        better_than("4k3/7p/8/3P4/8/8/8/4K3 w - - 0 1", "4k3/3p4/8/3P4/8/8/8/4K3 w - - 0 1");
        better_than("4k3/ppp5/8/8/8/8/PPP5/4K3 w - - 0 1", "4k3/ppp5/8/8/8/P7/P1P5/4K3 w - - 0 1");
        // A rook likes the open file, a king its pawns.
        better_than("4k3/p6p/8/8/8/8/P6P/3RK3 w - - 0 1", "4k3/p6p/8/8/8/8/P6P/R3K3 w - - 0 1");
        better_than(
            "rnbq1rk1/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1RK1 w - - 0 1",
            "rnbq1rk1/pppppppp/8/8/6PP/8/PPPPPP2/RNBQ1RK1 w - - 0 1",
        );
        // The bare king belongs in the corner.
        better_than("7k/8/8/8/4K3/8/8/R7 w - - 0 1", "8/8/3k4/8/4K3/8/8/R7 w - - 0 1");
    }

    #[test]
    fn drawish_material_is_called_drawish() {
        assert!(is_dead_draw(&Position::from_fen("4k3/8/8/8/8/8/8/4KB2 w - - 0 1").unwrap()));
        assert!(!is_dead_draw(&Position::from_fen("4k3/8/8/8/8/8/P7/4K3 w - - 0 1").unwrap()));
        assert!(score("4k3/8/8/3n4/8/8/8/R3K3 w - - 0 1") < 100, "rook against knight");
        assert!(score("4k3/8/8/8/8/8/8/R3K3 w - - 0 1") > 400, "rook against nothing");
    }
}
