//! Sliding attacks worked out square by square: the slow, obviously right way.
//!
//! Only used at compile time, to fill the lookup tables, and by
//! `examples/find_magics.rs`, which includes this file directly.

/// Square 0 is a1, 7 is h1, 63 is h8.
pub type Square = usize;
/// One bit per square.
pub type Bitboard = u64;

pub type Directions = [(i32, i32); 4];
pub const ROOK: Directions = [(0, 1), (1, 0), (0, -1), (-1, 0)];
pub const BISHOP: Directions = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

const fn step(square: Square, (file, rank): (i32, i32)) -> Option<Square> {
    let file = (square % 8) as i32 + file;
    let rank = (square / 8) as i32 + rank;
    if file < 0 || file > 7 || rank < 0 || rank > 7 {
        return None;
    }
    Some((rank * 8 + file) as Square)
}

/// Squares a slider on `square` attacks, stopping at (and including) the first
/// occupied one in each direction.
pub const fn slide(square: Square, occupied: Bitboard, directions: &Directions) -> Bitboard {
    let mut attacks = 0;
    let mut index = 0;
    while index < 4 {
        let mut at = square;
        while let Some(next) = step(at, directions[index]) {
            attacks |= 1 << next;
            if occupied & (1 << next) != 0 {
                break;
            }
            at = next;
        }
        index += 1;
    }
    attacks
}

/// Squares whose occupancy can change what `slide` returns. The last square of
/// each ray is left out: it is attacked whether or not something stands there.
pub const fn blocker_mask(square: Square, directions: &Directions) -> Bitboard {
    let mut mask = 0;
    let mut index = 0;
    while index < 4 {
        let mut at = square;
        while let Some(next) = step(at, directions[index]) {
            if step(next, directions[index]).is_some() {
                mask |= 1 << next;
            }
            at = next;
        }
        index += 1;
    }
    mask
}

/// Squares reached by single steps, for knights, kings and pawns.
pub const fn leap<const N: usize>(square: Square, steps: &[(i32, i32); N]) -> Bitboard {
    let mut attacks = 0;
    let mut index = 0;
    while index < N {
        if let Some(next) = step(square, steps[index]) {
            attacks |= 1 << next;
        }
        index += 1;
    }
    attacks
}
