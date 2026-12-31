//! What the search must get right whatever the evaluation thinks.

use std::time::{Duration, Instant};

use engine_rs::eval::evaluate;
use engine_rs::movegen::legal_moves;
use engine_rs::position::{Move, Position};
use engine_rs::search::{Limits, MATE, Report, Searcher, exchange};

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn position(fen: &str) -> Position {
    Position::from_fen(fen).unwrap()
}

fn find(position: &Position, name: &str) -> Move {
    *legal_moves(position).iter().find(|played| played.to_string() == name).expect(name)
}

fn search(fen: &str, limits: Limits) -> Report {
    Searcher::new(4).search(&position(fen), &[], limits, |_| ())
}

/// The same position with the colours swapped.
fn mirrored(fen: &str) -> String {
    let swap = |text: &str| -> String {
        let flip = |c: char| {
            if c.is_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }
        };
        text.chars().map(flip).collect()
    };
    let fields: Vec<&str> = fen.split(' ').collect();
    let board: Vec<String> = fields[0].split('/').rev().map(swap).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    format!("{} {side} {} - 0 1", board.join("/"), swap(fields[2]))
}

#[test]
fn finds_forced_mates_at_their_exact_distance() {
    for (fen, best, moves) in [
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7", 1),
        ("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", "a1a6", 2),
        ("r1b3kr/ppp1Bp1p/1b6/n2P4/2p3q1/2Q2N2/P4PPP/RN2R1K1 w - - 1 1", "c3h8", 3),
    ] {
        for fen in [fen.to_string(), mirrored(fen)] {
            let found = search(&fen, Limits::depth(8));
            assert_eq!(found.best().score, MATE - (2 * moves - 1), "{fen}");
            assert_eq!(
                found.best().moves.len() as i32,
                2 * moves - 1,
                "{fen}: {:?}",
                found.best().moves
            );
            if fen.contains(" w ") {
                assert_eq!(found.best().moves[0].to_string(), best);
            }
        }
    }
}

#[test]
fn the_line_can_be_played() {
    let mut board = position(KIWIPETE);
    let line = search(KIWIPETE, Limits::depth(7)).best().moves.clone();
    assert!(!line.is_empty());
    for played in line {
        assert!(legal_moves(&board).contains(&played), "{played}");
        board.make(played);
    }
}

#[test]
fn finished_games_have_a_result_and_no_move() {
    let mated = search("8/8/8/8/8/5k2/6q1/7K w - - 0 1", Limits::depth(5));
    assert_eq!((mated.best().score, mated.best().moves.len()), (-MATE, 0));
    let stalemated = search("7k/5Q2/8/6K1/8/8/8/8 b - - 0 1", Limits::depth(5));
    assert_eq!((stalemated.best().score, stalemated.best().moves.len()), (0, 0));
}

#[test]
fn knows_draws_by_repetition_fifty_moves_and_material() {
    // A queen and rook down, with a perpetual check on e8 and h5.
    let saved = search("6k1/6p1/5p2/7Q/8/8/qr6/7K w - - 0 1", Limits::depth(8));
    assert_eq!((saved.best().score, saved.best().moves[0].to_string().as_str()), (0, "h5e8"));

    // Winning, but nothing can be captured or pushed before the count runs out.
    let late = search("7k/8/8/8/8/8/8/KQ6 w - - 99 90", Limits::depth(5));
    assert_eq!(late.best().score, 0);

    // The capture that leaves two bare kings.
    assert_eq!(search("8/8/8/4k3/8/8/5q2/6K1 w - - 0 1", Limits::depth(4)).best().score, 0);
}

#[test]
fn a_position_from_earlier_in_the_game_is_a_repetition() {
    let mut board = position("7k/8/8/8/3Q4/8/8/K7 b - - 10 40");
    board.make(find(&board, "h8h7"));
    let mut searcher = Searcher::new(4);
    let fresh = searcher.search(&board, &[], Limits::depth(1), |_| ()).best().moves[0];

    // Say the game has already been where that move leads: now it only draws.
    let mut after = board.clone();
    after.make(fresh);
    searcher.clear();
    let again = searcher.search(&board, &[after.hash()], Limits::depth(1), |_| ());
    assert_ne!(again.best().moves[0], fresh);
    assert!(again.best().score > 500, "{}", again.best().score);
}

#[test]
fn stops_at_its_limits_but_always_has_a_move() {
    let starved = search(KIWIPETE, Limits { nodes: 1, ..Limits::depth(20) });
    assert_eq!((starved.depth, starved.best().moves.is_empty()), (1, false));

    let capped = search(KIWIPETE, Limits { nodes: 20_000, ..Limits::depth(40) });
    assert!(capped.nodes < 21_000 && capped.depth > 1, "{} nodes", capped.nodes);

    let started = Instant::now();
    let deadline = Some(started + Duration::from_millis(50));
    search(KIWIPETE, Limits { deadline, ..Limits::depth(40) });
    assert!(started.elapsed() < Duration::from_millis(500), "{:?}", started.elapsed());
}

#[test]
fn a_cleared_searcher_repeats_itself_exactly() {
    let mut searcher = Searcher::new(4);
    let board = position(KIWIPETE);
    let first = searcher.search(&board, &[], Limits::depth(6), |_| ());
    searcher.search(&position(Position::START), &[], Limits::depth(6), |_| ());
    searcher.clear();
    assert_eq!(searcher.search(&board, &[], Limits::depth(6), |_| ()), first);
}

#[test]
fn exchanges_count_every_recapture() {
    for (fen, name, gain) in [
        ("4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1", "d1d5", 100),
        ("4k3/8/4p3/3p4/8/8/8/3RK3 w - - 0 1", "d1d5", -400),
        ("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", 100), // the rook behind joins in
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 100),
        ("8/8/3k4/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", 100), // the king may not recapture
        ("8/8/3k4/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", -400), // now it may
        ("4k3/8/8/8/8/8/3r4/4K3 w - - 0 1", "e1d2", 500),
    ] {
        let board = position(fen);
        assert_eq!(exchange(&board, find(&board, name)), gain, "{fen} {name}");
    }
}

#[test]
fn the_evaluation_has_no_favourite_colour() {
    for fen in [
        KIWIPETE,
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "2k3rr/ppp2Q2/8/3P3p/7q/6N1/PP3PP1/2R2RK1 b - - 2 21",
    ] {
        assert_eq!(evaluate(&position(fen)), evaluate(&position(&mirrored(fen))), "{fen}");
    }
}

#[test]
fn a_pass_changes_only_the_turn_and_can_be_taken_back() {
    let mut board = position("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    let before = board.clone();
    let undo = board.pass();
    assert_eq!(board.hash(), board.full_hash());
    assert_eq!((board.side(), board.en_passant()), (!before.side(), None));
    board.unpass(undo);
    assert_eq!(board, before);
}
