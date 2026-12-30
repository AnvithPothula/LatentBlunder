//! Attack lookups. Every table is filled at compile time.

use crate::magic_factors::{BISHOP_FACTORS, ROOK_FACTORS};
use crate::rays::{BISHOP, Directions, ROOK, blocker_mask, leap, slide};
pub use crate::rays::{Bitboard, Square};

/// The squares of a bitboard, lowest first.
pub fn squares(mut board: Bitboard) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if board == 0 {
            return None;
        }
        let square = board.trailing_zeros() as Square;
        board &= board - 1;
        Some(square)
    })
}

#[derive(Clone, Copy)]
struct Magic {
    mask: Bitboard,
    factor: u64,
    shift: u32,
    offset: usize,
}

impl Magic {
    const fn index(&self, occupied: Bitboard) -> usize {
        self.offset + ((occupied & self.mask).wrapping_mul(self.factor) >> self.shift) as usize
    }
}

const fn magics(factors: &[u64; 64], directions: &Directions, start: usize) -> [Magic; 64] {
    let mut magics = [Magic { mask: 0, factor: 0, shift: 0, offset: 0 }; 64];
    let mut offset = start;
    let mut square = 0;
    while square < 64 {
        let mask = blocker_mask(square, directions);
        let bits = mask.count_ones();
        magics[square] = Magic { mask, factor: factors[square], shift: 64 - bits, offset };
        offset += 1 << bits;
        square += 1;
    }
    magics
}

const ROOK_ENTRIES: usize = 102_400;
const BISHOP_ENTRIES: usize = 5_248;
static ROOK_MAGICS: [Magic; 64] = magics(&ROOK_FACTORS, &ROOK, 0);
static BISHOP_MAGICS: [Magic; 64] = magics(&BISHOP_FACTORS, &BISHOP, ROOK_ENTRIES);

/// Fills one piece's share of the table. A factor that sends two different
/// attack sets to one slot stops the build.
const fn fill(
    table: &mut [Bitboard; ROOK_ENTRIES + BISHOP_ENTRIES],
    magics: &[Magic; 64],
    directions: &Directions,
) {
    let mut square = 0;
    while square < 64 {
        let magic = &magics[square];
        let mut blockers = 0u64;
        loop {
            let attacks = slide(square, blockers, directions);
            let slot = magic.index(blockers);
            assert!(table[slot] == 0 || table[slot] == attacks, "not a magic factor");
            table[slot] = attacks;
            // Steps through every subset of the mask, ending back at zero.
            blockers = blockers.wrapping_sub(magic.mask) & magic.mask;
            if blockers == 0 {
                break;
            }
        }
        square += 1;
    }
}

#[allow(long_running_const_eval)]
static SLIDER_ATTACKS: [Bitboard; ROOK_ENTRIES + BISHOP_ENTRIES] = {
    let mut table = [0; ROOK_ENTRIES + BISHOP_ENTRIES];
    fill(&mut table, &magics(&ROOK_FACTORS, &ROOK, 0), &ROOK);
    fill(&mut table, &magics(&BISHOP_FACTORS, &BISHOP, ROOK_ENTRIES), &BISHOP);
    table
};

const fn leaps<const N: usize>(steps: [(i32, i32); N]) -> [Bitboard; 64] {
    let mut table = [0; 64];
    let mut square = 0;
    while square < 64 {
        table[square] = leap(square, &steps);
        square += 1;
    }
    table
}

pub static KNIGHT_ATTACKS: [Bitboard; 64] =
    leaps([(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
pub static KING_ATTACKS: [Bitboard; 64] =
    leaps([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]);
/// Capture squares, by the pawn's colour (White first).
pub static PAWN_ATTACKS: [[Bitboard; 64]; 2] =
    [leaps([(-1, 1), (1, 1)]), leaps([(-1, -1), (1, -1)])];

pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    SLIDER_ATTACKS[ROOK_MAGICS[square].index(occupied)]
}

pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    SLIDER_ATTACKS[BISHOP_MAGICS[square].index(occupied)]
}

/// For each pair of squares sharing a rank, file or diagonal: the squares
/// strictly between them, or the whole line through both. Empty for other pairs.
const fn aligned(whole_line: bool) -> [[Bitboard; 64]; 64] {
    let mut table = [[0; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut b = 0;
        while b < 64 {
            let (ends_a, ends_b) = (1u64 << a, 1u64 << b);
            let mut index = 0;
            while index < 2 {
                let directions = if index == 0 { &ROOK } else { &BISHOP };
                if slide(a, 0, directions) & ends_b != 0 {
                    table[a][b] = if whole_line {
                        slide(a, 0, directions) & slide(b, 0, directions) | ends_a | ends_b
                    } else {
                        slide(a, ends_b, directions) & slide(b, ends_a, directions)
                    };
                }
                index += 1;
            }
            b += 1;
        }
        a += 1;
    }
    table
}

#[allow(long_running_const_eval)]
pub static BETWEEN: [[Bitboard; 64]; 64] = aligned(false);
#[allow(long_running_const_eval)]
pub static LINE: [[Bitboard; 64]; 64] = aligned(true);
