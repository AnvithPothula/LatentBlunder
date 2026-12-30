//! Strictly legal moves, found from pins and checks rather than by trying each.

use std::ops::Deref;

use crate::bitboard::{
    BETWEEN, Bitboard, KING_ATTACKS, KNIGHT_ATTACKS, LINE, PAWN_ATTACKS, Square, bishop_attacks,
    rook_attacks, squares,
};
use crate::position::{CASTLES, Color, Move, Piece, Position};

/// Moves on the stack. 218 is the most any reachable position has.
pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl MoveList {
    fn push(&mut self, played: Move) {
        self.moves[self.len] = played;
        self.len += 1;
    }
}

impl Deref for MoveList {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

/// Every legal move for the side to move. None means checkmate or stalemate.
pub fn legal_moves(position: &Position) -> MoveList {
    let mut list = MoveList { moves: [Move::default(); 256], len: 0 };
    let us = position.side();
    let (own, enemy) = (position.color(us), position.color(!us));
    let occupied = own | enemy;
    let king = position.king(us);
    let checkers = position.attackers(king, occupied) & enemy;

    // The king is lifted off the board: it cannot hide behind itself.
    let without_king = occupied ^ 1 << king;
    for to in squares(KING_ATTACKS[king] & !own) {
        if position.attackers(to, without_king) & enemy == 0 {
            list.push(Move::normal(king, to));
        }
    }
    if checkers.count_ones() > 1 {
        return list; // Only the king can answer two checks.
    }
    // In check, any other piece must capture the checker or block it.
    let targets = if checkers != 0 {
        checkers | BETWEEN[king][checkers.trailing_zeros() as Square]
    } else {
        castling_moves(position, king, &mut list);
        !own
    };

    let queens = position.pieces(Piece::Queen);
    let rooks = position.pieces(Piece::Rook) | queens;
    let bishops = position.pieces(Piece::Bishop) | queens;
    // Seen from the king through its own men, these sliders pin a lone one.
    let snipers =
        (rook_attacks(king, enemy) & rooks | bishop_attacks(king, enemy) & bishops) & enemy;
    let mut pinned: Bitboard = 0;
    for sniper in squares(snipers) {
        let shield = BETWEEN[king][sniper] & own;
        if shield.count_ones() == 1 {
            pinned |= shield;
        }
    }
    let allowed = |from: Square| {
        if pinned & 1 << from != 0 { targets & LINE[king][from] } else { targets }
    };

    // A pinned knight never has a move that stays on the line.
    for from in squares(position.of(us, Piece::Knight) & !pinned) {
        for to in squares(KNIGHT_ATTACKS[from] & targets) {
            list.push(Move::normal(from, to));
        }
    }
    for from in squares(own & bishops) {
        for to in squares(bishop_attacks(from, occupied) & allowed(from)) {
            list.push(Move::normal(from, to));
        }
    }
    for from in squares(own & rooks) {
        for to in squares(rook_attacks(from, occupied) & allowed(from)) {
            list.push(Move::normal(from, to));
        }
    }

    let (home, last) = if us == Color::White { (1, 7) } else { (6, 0) };
    let ahead = |from: Square| if us == Color::White { from + 8 } else { from - 8 };
    for from in squares(position.of(us, Piece::Pawn)) {
        let attacks = PAWN_ATTACKS[us as usize][from];
        let mut reach = attacks & enemy;
        let one = ahead(from);
        if occupied & 1 << one == 0 {
            reach |= 1 << one;
            if from / 8 == home && occupied & 1 << ahead(one) == 0 {
                reach |= 1 << ahead(one);
            }
        }
        for to in squares(reach & allowed(from)) {
            if to / 8 == last {
                for piece in Piece::PROMOTIONS {
                    list.push(Move::promotion(from, to, piece));
                }
            } else {
                list.push(Move::normal(from, to));
            }
        }
        if let Some(to) = position.en_passant().filter(|&to| attacks & 1 << to != 0) {
            // Two pawns leave one rank at once, which no pin mask describes, so
            // look at the board it leaves behind.
            let captured = 1 << (from / 8 * 8 + to % 8);
            let after = occupied ^ 1 << from ^ captured | 1 << to;
            if position.attackers(king, after) & enemy & !captured == 0 {
                list.push(Move::en_passant(from, to));
            }
        }
    }
    list
}

/// Assumes the king is not in check.
fn castling_moves(position: &Position, king: Square, list: &mut MoveList) {
    let us = position.side();
    let enemy = position.color(!us);
    for castle in &CASTLES[us as usize * 2..us as usize * 2 + 2] {
        let to = castle.king.1;
        let path = BETWEEN[king][to] | 1 << to;
        if position.may_castle(castle)
            && squares(path)
                .all(|square| position.attackers(square, position.occupied()) & enemy == 0)
        {
            list.push(Move::castling(king, to));
        }
    }
}

/// Move sequences of exactly `depth` moves: the standard move generator check.
pub fn perft(position: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(position);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for &played in moves.iter() {
        let undo = position.make(played);
        nodes += perft(position, depth - 1);
        position.unmake(played, undo);
    }
    nodes
}
