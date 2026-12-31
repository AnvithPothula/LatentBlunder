//! The program itself, spoken to through its input and output.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Output, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::thread;
use std::time::Duration;

fn start(arguments: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_engine-rs"))
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Sends everything at once and waits for the program to end.
fn answer(arguments: &[&str], input: &str) -> Output {
    let mut child = start(arguments);
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

fn batch(threads: &str, input: &str) -> Vec<String> {
    let output = answer(&["batch", threads], input);
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap().lines().map(String::from).collect()
}

/// A conversation, for commands whose timing matters.
struct Session {
    child: Child,
    input: ChildStdin,
    output: Receiver<String>,
}

impl Session {
    fn uci() -> Session {
        let mut child = start(&[]);
        let input = child.stdin.take().unwrap();
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let (sender, output) = channel();
        thread::spawn(move || lines.map_while(Result::ok).try_for_each(|line| sender.send(line)));
        Session { child, input, output }
    }

    fn send(&mut self, text: &str) {
        writeln!(self.input, "{text}").unwrap();
    }

    /// Every line up to the first that starts with `start`.
    fn until(&self, start: &str) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            lines.push(self.output.recv_timeout(Duration::from_secs(20)).expect(start));
            if lines.last().unwrap().starts_with(start) {
                return lines;
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn a_batch_answers_every_line_in_order() {
    let input = "5 5
r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4
not a position
7k/5Q2/8/6K1/8/8/8/8 b - - 0 1
startpos moves f2f3 e7e5 g2g4 d8h4
startpos moves e2e5
1 1
7k/8/8/8/8/8/8/KQ6 b - - 0 1
";
    let answers = batch("3", input);
    assert_eq!(answers[0], "mate 1 h5f7");
    assert!(answers[1].starts_with("error "));
    assert_eq!(answers[2], "cp 0 -"); // Stalemate.
    assert_eq!(answers[3], "mate 0 -");
    assert!(answers[4].starts_with("error illegal move"));
    assert!(answers[5].starts_with("cp -"), "for the side to move: {}", answers[5]);
    assert_eq!(answers.len(), 6);
}

#[test]
fn a_batch_score_does_not_depend_on_the_threads() {
    let moves = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3", "a2a3", "h2h4", "f2f4"];
    let lines: Vec<String> = moves.iter().map(|m| format!("startpos moves {m}\n")).collect();
    let input = format!("6 {}\n{}", lines.len() * 3, lines.concat().repeat(3));
    let alone = batch("1", &input);
    assert_eq!(alone, batch("8", &input));
    assert_eq!(alone[..8], alone[8..16]);
}

#[test]
fn a_batch_knows_the_game_so_far() {
    // Black's only move allows mate, unless it repeats the game's second position.
    let fen = "7k/8/6K1/8/8/8/8/R7 b - - 0 1";
    let answers = batch("1", &format!("4 2\n{fen}\n{fen} moves h8g8 a1b1 g8h8 b1a1\n"));
    assert_eq!(answers, ["mate -1 h8g8", "cp 0 h8g8"]);
}

#[test]
fn a_broken_batch_is_an_error() {
    for input in ["6\n", "0 1\nstartpos\n", "6 2\nstartpos\n", "startpos\n"] {
        let output = answer(&["batch"], input);
        assert!(!output.status.success(), "{input:?}");
        assert!(output.stdout.is_empty() && !output.stderr.is_empty(), "{input:?}");
    }
}

#[test]
fn uci_introduces_itself_and_reports_several_lines() {
    let mut session = Session::uci();
    session.send("uci");
    let hello = session.until("uciok");
    assert!(hello[0].starts_with("id name "));
    assert!(hello.iter().any(|line| line.starts_with("option name MultiPV type spin")));

    session.send("setoption name MultiPV value 3\nposition startpos moves e2e4\ngo depth 5");
    let lines = session.until("bestmove");
    let deepest: Vec<Vec<&str>> = lines
        .iter()
        .filter(|line| line.starts_with("info depth 5 "))
        .map(|line| line.split(' ').collect())
        .collect();
    assert_eq!(deepest.len(), 3);
    let after = |words: &[&str], name: &str| -> String {
        words[words.iter().position(|&word| word == name).unwrap() + 1].into()
    };
    let scores: Vec<i32> = deepest.iter().map(|l| after(l, "cp").parse().unwrap()).collect();
    assert!(scores.is_sorted_by(|a, b| a >= b), "{scores:?}");
    let firsts: Vec<String> = deepest.iter().map(|line| after(line, "pv")).collect();
    assert!(firsts[0] != firsts[1] && firsts[1] != firsts[2] && firsts[0] != firsts[2]);
    assert_eq!(lines.last().unwrap(), &format!("bestmove {}", firsts[0]));
}

#[test]
fn uci_keeps_to_the_moves_it_is_given() {
    let mut session = Session::uci();
    session.send("setoption name MultiPV value 5\ngo searchmoves a2a3 h2h4 depth 4");
    let lines = session.until("bestmove");
    let shown = lines.iter().filter(|line| line.starts_with("info depth 4 ")).count();
    assert_eq!(shown, 2);
    assert!(["bestmove a2a3", "bestmove h2h4"].contains(&lines.last().unwrap().as_str()));
}

#[test]
fn uci_searches_until_told_to_stop() {
    let mut session = Session::uci();
    // The second position is a mate, found long before the stop.
    for position in ["startpos", "fen 6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"] {
        session.send(&format!("position {position}\ngo infinite"));
        session.until("info depth 1 ");
        session.send("isready");
        let lines = session.until("readyok");
        assert!(!lines.iter().any(|line| line.starts_with("bestmove")));
        let early = session.output.recv_timeout(Duration::from_millis(100));
        assert!(!early.is_ok_and(|line| line.starts_with("bestmove")));
        session.send("stop");
        session.until("bestmove");
    }
    session.send("position fen kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1\ngo mate 2");
    assert!(session.until("bestmove").iter().any(|line| line.contains(" score mate 2 ")));
    // A new search does not inherit the last one's stop.
    session.send("position startpos\ngo depth 6");
    assert!(session.until("bestmove").iter().any(|line| line.starts_with("info depth 6 ")));
}

#[test]
fn uci_moves_within_its_clock_and_ends_at_a_finished_game() {
    let mut session = Session::uci();
    session.send("go wtime 600 btime 1 winc 0 binc 0");
    session.until("bestmove ");
    session.send("position fen 7k/5Q2/8/6K1/8/8/8/8 b - - 0 1\ngo movetime 50");
    let lines = session.until("bestmove");
    assert_eq!(lines.last().unwrap(), "bestmove (none)");
}

#[test]
fn uci_ends_rather_than_search_the_wrong_position() {
    for input in ["position startpos moves e2e5", "position fen rubbish", "go depth soon"] {
        let output = answer(&[], &format!("{input}\ngo depth 1\n"));
        assert!(!output.status.success() && !output.stderr.is_empty(), "{input}");
    }
    assert!(answer(&[], "nonsense\nisready\n").status.success());
}
