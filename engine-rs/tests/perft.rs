//! Move counts against published totals. Any missed or illegal move shows here.

use engine_rs::movegen::{legal_moves, perft};
use engine_rs::position::Position;

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn check(name: &str, fen: &str, depth: u32, expected: u64) {
    let mut position = Position::from_fen(fen).unwrap();
    let before = position.clone();
    assert_eq!(perft(&mut position, depth), expected, "{name}: {fen}");
    assert_eq!(position, before, "{name}: perft left the position changed");
}

#[test]
fn start_position() {
    check("start", Position::START, 6, 119_060_324);
}

#[test]
fn kiwipete() {
    check("kiwipete", KIWIPETE, 5, 193_690_690);
}

#[test]
fn en_passant() {
    check("open lines", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083);
    check("exposes the king", "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1_134_888);
    check("captures the checker", "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1_440_467);
}

#[test]
fn castling() {
    check("gives check", "5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661_072);
    check("gives check, long", "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803_711);
    check("rook captured", "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1_274_206);
    check("through check", "r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1_720_476);
}

#[test]
fn promotion() {
    check("both sides", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", 5, 3_605_103);
    check("out of check", "2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3_821_001);
    check(
        "with castling",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        5,
        15_833_292,
    );
    check(
        "captures a rook",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        5,
        89_941_194,
    );
}

/// Walks every line, checking the running hash and the exact undo at each node.
fn walk(position: &mut Position, depth: u32) {
    assert_eq!(position.hash(), position.full_hash(), "{}", position.to_fen());
    assert_eq!(&Position::from_fen(&position.to_fen()).unwrap(), position);
    if depth == 0 {
        return;
    }
    for &played in legal_moves(position).iter() {
        let before = position.clone();
        let undo = position.make(played);
        walk(position, depth - 1);
        position.unmake(played, undo);
        assert_eq!(position, &before, "{played} was not undone");
    }
}

#[test]
fn hash_fen_and_undo_agree_everywhere() {
    for fen in [
        Position::START,
        KIWIPETE,
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    ] {
        walk(&mut Position::from_fen(fen).unwrap(), 3);
    }
}

fn play(moves: &str) -> Position {
    let mut position = Position::from_fen(Position::START).unwrap();
    for wanted in moves.split(' ') {
        let list = legal_moves(&position);
        let played = list.iter().find(|played| played.to_string() == wanted).unwrap();
        position.make(*played);
    }
    position
}

#[test]
fn the_hash_is_of_the_position_not_the_route() {
    assert_eq!(play("g1f3 g8f6 b1c3").hash(), play("b1c3 g8f6 g1f3").hash());
    // Nothing can capture on e3, so the double step leaves no trace.
    assert_eq!(play("e2e4").to_fen(), "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    // Same squares, but the king has moved: castling is gone.
    assert_ne!(play("e2e4 e7e5 e1e2 e8e7 e2e1 e7e8").hash(), play("e2e4 e7e5").hash());
}

#[test]
fn no_moves_in_checkmate_or_stalemate() {
    let mate = play("f2f3 e7e5 g2g4 d8h4");
    assert!(mate.in_check() && legal_moves(&mate).is_empty());
    let stalemate = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    assert!(!stalemate.in_check() && legal_moves(&stalemate).is_empty());
}

#[test]
fn bad_fens_are_refused_and_empty_claims_dropped() {
    for fen in [
        "",
        "8/8/8/8 w - - 0 1",
        "9/8/8/8/8/8/8/K1k5 w - - 0 1",
        "ppppppppp/8/8/8/8/8/8/K1k5 w - - 0 1",
        "8/8/8/8/8/8/8/K7 w - - 0 1",
        "8/8/8/8/8/8/8/KKk5 w - - 0 1",
        "P7/8/8/8/8/8/8/K1k5 w - - 0 1",
        "QQQQQQQQ/QQQQQQQQ/8/8/8/8/8/K1k5 w - - 0 1",
        "k7/8/8/8/8/8/8/R6K w - - 0 1", // Black is in check with White to move.
        "k7/8/8/8/8/8/8/7K x - - 0 1",
        "k7/8/8/8/8/8/8/7K w Z - 0 1",
        "k7/8/8/8/8/8/8/7K w - e9 0 1",
        "k7/8/8/8/8/8/8/7K w - - -1 1",
        "é7/8/8/8/8/8/8/7K w - - 0 1",
    ] {
        assert!(Position::from_fen(fen).is_err(), "accepted {fen:?}");
    }
    let claims = Position::from_fen("k7/8/8/8/8/8/8/7K w KQkq e6").unwrap();
    assert_eq!(claims.to_fen(), "k7/8/8/8/8/8/8/7K w - - 0 1");
}
