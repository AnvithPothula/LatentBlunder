//! Scoring many positions at once, across threads.
//!
//! The format is described in the README. Every position is searched from a
//! clean slate, so its score does not depend on the others or on the threads.

use std::io::{BufRead, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::search::{Limits, Searcher};
use crate::uci::{Game, score_text};

/// Plenty at the depths used in bulk, and quick to wipe between positions.
const TABLE_MEGABYTES: usize = 1;

/// Answers batches until the input ends.
pub fn run(input: impl BufRead, mut output: impl Write, threads: usize) -> Result<(), String> {
    let mut searchers: Vec<Searcher> =
        (0..threads.max(1)).map(|_| Searcher::new(TABLE_MEGABYTES)).collect();
    let mut lines = input.lines();
    while let Some(header) = lines.next() {
        let header = header.map_err(|error| error.to_string())?;
        let (depth, count) = read_header(&header)?;
        let mut positions = Vec::new();
        for _ in 0..count {
            let line = lines.next().ok_or("the input ended inside a batch")?;
            positions.push(line.map_err(|error| error.to_string())?);
        }
        let mut answers = score(&positions, depth, &mut searchers).join("\n");
        answers.push('\n');
        output.write_all(answers.as_bytes()).map_err(|error| error.to_string())?;
        output.flush().map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn read_header(line: &str) -> Result<(u32, usize), String> {
    let bad = || format!("expected \"DEPTH COUNT\", got {line:?}");
    let words: Vec<&str> = line.split_whitespace().collect();
    let [depth, count] = words[..] else { return Err(bad()) };
    match (depth.parse(), count.parse()) {
        (Ok(depth), Ok(count)) if depth > 0 && count > 0 => Ok((depth, count)),
        _ => Err(bad()),
    }
}

/// One answer for each position, in the same order.
fn score(positions: &[String], depth: u32, searchers: &mut [Searcher]) -> Vec<String> {
    let next = AtomicUsize::new(0);
    let answers = Mutex::new(vec![String::new(); positions.len()]);
    thread::scope(|scope| {
        for searcher in searchers.iter_mut().take(positions.len()) {
            let (next, answers) = (&next, &answers);
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(text) = positions.get(index) else { break };
                    let answer = score_one(text, depth, searcher);
                    answers.lock().expect("no thread panics")[index] = answer;
                }
            });
        }
    });
    answers.into_inner().expect("no thread panics")
}

fn score_one(text: &str, depth: u32, searcher: &mut Searcher) -> String {
    let game = match Game::read(text) {
        Ok(game) => game,
        Err(message) => return format!("error {message}"),
    };
    searcher.clear();
    let found = searcher.search(&game.position, &game.before, Limits::depth(depth), |_| ());
    let best = found.best();
    let played = best.moves.first().map_or("-".into(), ToString::to_string);
    format!("{} {played}", score_text(best.score))
}
