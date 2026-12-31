//! The Universal Chess Interface: how chess programs talk to an engine.
//!
//! Unknown commands are ignored, as the protocol asks. A known one that makes no
//! sense ends the program: searching the wrong position would be worse.

use std::io::BufRead;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::movegen::legal_moves;
use crate::position::{Color, Move, Position};
use crate::search::{Limits, MATE, MATE_FOUND, Report, Searcher};

const DEFAULT_MEGABYTES: usize = 16;
const MAX_MEGABYTES: usize = 1024;
const MAX_LINES: usize = 256;
/// Kept back on every move, for the time it takes to send it.
const OVERHEAD: Duration = Duration::from_millis(20);

/// A position, and the hashes of those before it in the game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Game {
    pub position: Position,
    pub before: Vec<u64>,
}

impl Game {
    /// Reads `FEN [moves MOVE...]`. `startpos` can stand in for the FEN.
    pub fn read(text: &str) -> Result<Game, String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let split = words.iter().position(|&word| word == "moves").unwrap_or(words.len());
        let (fen, moves) = words.split_at(split);
        let position = match fen {
            ["startpos"] => Position::from_fen(Position::START)?,
            _ => Position::from_fen(&fen.join(" "))?,
        };
        let mut game = Game { position, before: Vec::new() };
        for name in moves.iter().skip(1) {
            let played = read_move(&game.position, name)?;
            game.before.push(game.position.hash());
            game.position.make(played);
        }
        Ok(game)
    }
}

fn read_move(position: &Position, name: &str) -> Result<Move, String> {
    let moves = legal_moves(position);
    let found = moves.iter().find(|played| played.to_string() == name);
    found.copied().ok_or_else(|| format!("illegal move {name:?} in {}", position.to_fen()))
}

/// `cp 35` or `mate -2`, for the side to move. `mate 0` means already mated.
pub fn score_text(score: i32) -> String {
    if score.abs() > MATE_FOUND {
        format!("mate {}", (MATE - score.abs() + 1) / 2 * score.signum())
    } else {
        format!("cp {score}")
    }
}

/// Moves separated by spaces.
pub fn moves_text(moves: &[Move]) -> String {
    moves.iter().map(Move::to_string).collect::<Vec<_>>().join(" ")
}

/// Answers commands until `quit` or the end of the input.
pub fn run(input: impl BufRead) -> Result<(), String> {
    let mut engine = Engine::new();
    for line in input.lines() {
        let line = line.map_err(|error| error.to_string())?;
        let (command, rest) = line.trim().split_once(char::is_whitespace).unwrap_or((&line, ""));
        match command.trim() {
            "uci" => {
                println!("id name engine-rs {}", env!("CARGO_PKG_VERSION"));
                println!("id author the LatentBlunder project");
                println!(
                    "option name Hash type spin default {DEFAULT_MEGABYTES} min 1 max {MAX_MEGABYTES}"
                );
                println!("option name MultiPV type spin default 1 min 1 max {MAX_LINES}");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => engine.idle().clear(),
            "setoption" => engine.set_option(rest)?,
            "position" => {
                let rest = rest.trim();
                engine.game = Game::read(rest.strip_prefix("fen ").unwrap_or(rest))?;
            }
            "go" => engine.go(rest)?,
            "stop" => engine.stop(),
            "quit" => break,
            _ => {}
        }
    }
    engine.stop();
    Ok(())
}

struct Engine {
    game: Game,
    lines: usize,
    stop: Arc<AtomicBool>,
    /// `None` while the search thread has it.
    searcher: Option<Searcher>,
    thread: Option<JoinHandle<Searcher>>,
}

impl Engine {
    fn new() -> Engine {
        let searcher = Searcher::new(DEFAULT_MEGABYTES);
        Engine {
            game: Game::read("startpos").expect("the start position is valid"),
            lines: 1,
            stop: searcher.stop.clone(),
            searcher: Some(searcher),
            thread: None,
        }
    }

    /// Ends any search, which still prints its best move.
    fn stop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stop.store(true, Ordering::Relaxed);
            thread.thread().unpark();
            self.searcher = Some(thread.join().expect("the search does not panic"));
        }
    }

    fn idle(&mut self) -> &mut Searcher {
        self.stop();
        self.searcher.as_mut().expect("no search is running")
    }

    fn set_option(&mut self, text: &str) -> Result<(), String> {
        let bad = || format!("bad option {text:?}");
        let words: Vec<&str> = text.split_whitespace().collect();
        let ["name", name, "value", value] = words[..] else { return Err(bad()) };
        let value: usize = value.parse().map_err(|_| bad())?;
        match name.to_lowercase().as_str() {
            "hash" if (1..=MAX_MEGABYTES).contains(&value) => {
                self.stop();
                let searcher = Searcher::new(value);
                self.stop = searcher.stop.clone();
                self.searcher = Some(searcher);
            }
            "multipv" if (1..=MAX_LINES).contains(&value) => self.lines = value,
            _ => return Err(bad()),
        }
        Ok(())
    }

    fn go(&mut self, text: &str) -> Result<(), String> {
        self.stop();
        let started = Instant::now();
        let (mut limits, endless) = read_limits(text, &self.game.position, started)?;
        limits.lines = self.lines;
        self.stop.store(false, Ordering::Relaxed);
        let mut searcher = self.searcher.take().expect("the last search was stopped");
        let game = self.game.clone();
        self.thread = Some(thread::spawn(move || {
            let show = |found: &Report| show(found, started);
            let found = searcher.search(&game.position, &game.before, limits, show);
            // An endless search may finish early, but only answers when told to.
            while endless && !searcher.stop.load(Ordering::Relaxed) {
                thread::park();
            }
            match found.best().moves.first() {
                Some(played) => println!("bestmove {played}"),
                None => println!("bestmove (none)"),
            }
            searcher
        }));
        Ok(())
    }
}

/// What `go` asked for, and whether to wait for `stop` before answering.
fn read_limits(text: &str, position: &Position, now: Instant) -> Result<(Limits, bool), String> {
    let mut limits = Limits::depth(u32::MAX);
    let mut endless = true;
    let (mut clock, mut increment, mut moves_left) = (None, 0, 30);
    let (our_clock, our_increment) = match position.side() {
        Color::White => ("wtime", "winc"),
        Color::Black => ("btime", "binc"),
    };
    let mut words = text.split_whitespace().peekable();
    while let Some(word) = words.next() {
        if word == "infinite" {
            continue;
        }
        if word == "searchmoves" {
            // Moves are the only words with a digit second.
            let is_move = |word: &&str| word.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
            while let Some(name) = words.next_if(is_move) {
                limits.only.push(read_move(position, name)?);
            }
            continue;
        }
        let value = words.next().and_then(|value| value.parse::<i64>().ok());
        let value = value.ok_or_else(|| format!("bad go command {text:?}"))?;
        let count = value.max(0) as u64;
        match word {
            "depth" => limits.depth = count.min(u32::MAX.into()) as u32,
            "mate" => {} // Every search ends once it has found a mate.
            "nodes" => limits.nodes = count,
            "movetime" => limits.deadline = now.checked_add(Duration::from_millis(count)),
            "movestogo" => moves_left = count.clamp(1, 30),
            _ if word == our_clock => clock = Some(count),
            _ if word == our_increment => increment = count,
            "wtime" | "btime" | "winc" | "binc" => continue,
            _ => return Err(format!("bad go command {text:?}")),
        }
        endless = false;
    }
    if let Some(clock) = clock {
        // An even share of the clock, but never more than half of it.
        let share = (clock / moves_left + increment * 3 / 4).min(clock / 2);
        let budget = Duration::from_millis(share).saturating_sub(OVERHEAD);
        limits.deadline = now.checked_add(budget);
    }
    Ok((limits, endless))
}

fn show(found: &Report, started: Instant) {
    let elapsed = started.elapsed();
    let speed = (found.nodes as f64 / elapsed.as_secs_f64().max(1e-6)) as u64;
    for (index, line) in found.lines.iter().enumerate() {
        println!(
            "info depth {} multipv {} score {} nodes {} nps {speed} time {} pv {}",
            found.depth,
            index + 1,
            score_text(line.score),
            found.nodes,
            elapsed.as_millis(),
            moves_text(&line.moves)
        );
    }
}
