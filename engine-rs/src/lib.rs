//! LatentBlunder's own chess engine. Standard chess only, no Chess960.

pub mod batch;
pub mod bitboard;
pub mod eval;
mod magic_factors;
pub mod movegen;
pub mod position;
mod rays;
pub mod search;
pub mod uci;
