//! Finds the magic factors in `src/magic_factors.rs`.
//!
//! It must run without the library, which needs its output to compile:
//!
//! ```bash
//! rustc --edition 2024 -O examples/find_magics.rs -o target/find_magics
//! target/find_magics > src/magic_factors.rs
//! ```
//!
//! A factor is magic for a square when multiplying every possible set of
//! blockers by it leaves a distinct attack set's index in the top bits. There is
//! no formula for one, so this tries sparse random numbers until one works.

#[allow(dead_code)]
#[path = "../src/rays.rs"]
mod rays;

use rays::{BISHOP, Directions, ROOK, blocker_mask, slide};

/// splitmix64 (Steele, Lea and Flood, 2014).
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn find(square: usize, directions: &Directions, state: &mut u64) -> u64 {
    let mask = blocker_mask(square, directions);
    let shift = 64 - mask.count_ones();
    let mut cases = Vec::new();
    let mut blockers = 0u64;
    loop {
        cases.push((blockers, slide(square, blockers, directions)));
        blockers = blockers.wrapping_sub(mask) & mask;
        if blockers == 0 {
            break;
        }
    }
    'candidate: loop {
        let factor = random(state) & random(state) & random(state);
        let mut table = vec![0u64; cases.len()];
        for &(blockers, attacks) in &cases {
            let slot = &mut table[(blockers.wrapping_mul(factor) >> shift) as usize];
            if *slot != 0 && *slot != attacks {
                continue 'candidate;
            }
            *slot = attacks;
        }
        return factor;
    }
}

fn main() {
    let mut state = 2026;
    println!("//! Written by `examples/find_magics.rs`. Do not edit.\n");
    for (name, directions) in [("ROOK", ROOK), ("BISHOP", BISHOP)] {
        println!("#[rustfmt::skip]\npub const {name}_FACTORS: [u64; 64] = [");
        for square in 0..64 {
            println!("    0x{:016X},", find(square, &directions, &mut state));
        }
        println!("];");
    }
}
