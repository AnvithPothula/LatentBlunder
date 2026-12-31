//! `engine-rs`: speaks UCI, for chess programs to run.
//! `engine-rs batch [THREADS]`: scores many positions at once.
//! `engine-rs perft DEPTH [FEN]`: positions after each move, then the total.
//! `engine-rs search DEPTH [FEN]`: the best line at each depth.

use std::io::{stdin, stdout};
use std::process::ExitCode;
use std::thread::available_parallelism;
use std::time::Instant;

use engine_rs::batch;
use engine_rs::movegen::{legal_moves, perft};
use engine_rs::position::Position;
use engine_rs::search::{Limits, Searcher};
use engine_rs::uci::{self, moves_text, score_text};

const TABLE_MEGABYTES: usize = 64;

fn run(arguments: &[String]) -> Result<(), String> {
    let usage = "usage: engine-rs [batch [THREADS] | perft DEPTH [FEN] | search DEPTH [FEN]]";
    match arguments {
        [] => return uci::run(stdin().lock()),
        [command] if command == "batch" => {
            let threads = available_parallelism().map_or(1, usize::from);
            return batch::run(stdin().lock(), stdout().lock(), threads);
        }
        [command, threads] if command == "batch" => {
            let threads = threads.parse().ok().filter(|threads| (1..=256).contains(threads));
            return batch::run(stdin().lock(), stdout().lock(), threads.ok_or(usage)?);
        }
        _ => {}
    }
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
        println!(
            "depth {} score {} nodes {} ms {} line {}",
            found.depth,
            score_text(found.best().score),
            found.nodes,
            started.elapsed().as_millis(),
            moves_text(&found.best().moves)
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
