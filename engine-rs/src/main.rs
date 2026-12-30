//! `engine-rs perft DEPTH [FEN]`: positions after each move, then the total.

use std::process::ExitCode;
use std::time::Instant;

use engine_rs::movegen::{legal_moves, perft};
use engine_rs::position::Position;

fn run(arguments: &[String]) -> Result<(), String> {
    let usage = "usage: engine-rs perft DEPTH [FEN]";
    let [command, depth, fen @ ..] = arguments else {
        return Err(usage.into());
    };
    let depth: u32 = depth.parse().ok().filter(|&depth| depth > 0).ok_or(usage)?;
    if command != "perft" {
        return Err(usage.into());
    }
    let fen = if fen.is_empty() { Position::START.into() } else { fen.join(" ") };
    let mut position = Position::from_fen(&fen)?;
    let started = Instant::now();
    let mut total = 0;
    for &played in legal_moves(&position).iter() {
        let undo = position.make(played);
        let nodes = perft(&mut position, depth - 1);
        position.unmake(played, undo);
        println!("{played}: {nodes}");
        total += nodes;
    }
    let seconds = started.elapsed().as_secs_f64();
    println!("\n{total} in {seconds:.2}s ({:.0} million a second)", total as f64 / seconds / 1e6);
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
