//! `engine-rs perft DEPTH [FEN]`: positions after each move, then the total.
//! `engine-rs search DEPTH [FEN]`: the best line at each depth.

use std::process::ExitCode;
use std::time::Instant;

use engine_rs::movegen::{legal_moves, perft};
use engine_rs::position::{Move, Position};
use engine_rs::search::{Limits, MATE, MATE_FOUND, Searcher};

const TABLE_MEGABYTES: usize = 64;

fn run(arguments: &[String]) -> Result<(), String> {
    let usage = "usage: engine-rs perft|search DEPTH [FEN]";
    let [command, depth, fen @ ..] = arguments else {
        return Err(usage.into());
    };
    let depth: u32 = depth.parse().ok().filter(|&depth| depth > 0).ok_or(usage)?;
    let fen = if fen.is_empty() { Position::START.into() } else { fen.join(" ") };
    let position = Position::from_fen(&fen)?;
    match command.as_str() {
        "perft" => count(position, depth),
        "search" => look_ahead(&position, depth),
        _ => return Err(usage.into()),
    }
    Ok(())
}

fn count(mut position: Position, depth: u32) {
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
}

fn look_ahead(position: &Position, depth: u32) {
    let started = Instant::now();
    Searcher::new(TABLE_MEGABYTES).search(position, &[], Limits::depth(depth), |found| {
        let score = if found.score.abs() > MATE_FOUND {
            let moves = (MATE - found.score.abs() + 1) / 2;
            format!("mate {}", moves * found.score.signum())
        } else {
            format!("{:+}", found.score)
        };
        let line: Vec<String> = found.line.iter().map(Move::to_string).collect();
        let milliseconds = started.elapsed().as_millis();
        println!(
            "depth {} score {score} nodes {} ms {milliseconds} line {}",
            found.depth,
            found.nodes,
            line.join(" ")
        );
    });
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
