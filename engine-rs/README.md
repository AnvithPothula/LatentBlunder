# engine-rs

LatentBlunder's own chess engine, written from scratch in Rust with no
dependencies. It isn't connected to the bot yet.

- [x] Move generation
- [x] Search and evaluation
- [x] UCI and batch scoring
- [ ] Connection to the bot
- [ ] Comparison with Stockfish

## Use

With [Rust](https://rustup.rs) installed, from this folder:

```bash
cargo run --release                     # speak UCI
cargo run --release -- batch            # score many positions at once
cargo run --release -- perft 6          # count move sequences from the start
cargo run --release -- search 8         # best line at each depth
cargo test                              # run every check
```

`perft` and `search` also take a position: `search 8 "<FEN>"`.

### UCI

Any chess program that speaks [UCI](https://www.chessprogramming.org/UCI) can run
`target/release/engine-rs`, including python-chess. It supports:

- the options `Hash` (megabytes) and `MultiPV` (how many moves to report)
- `go` with `depth`, `nodes`, `movetime`, clocks, `mate`, `searchmoves` and
  `infinite`, and `stop`

An illegal position or a malformed command ends the program with an error, so it
never searches the wrong position.

### Batches

`engine-rs batch [THREADS]` reads batches until its input ends. It uses every core
unless told otherwise. A batch is a line with the depth and the number of
positions, then one position per line:

```text
6 3
r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4
startpos moves f2f3 e7e5 g2g4 d8h4
nonsense
```

A position is a FEN or `startpos`. Adding `moves` and the moves played since lets
it see repetitions. It answers once the batch is done, with one line per position
in the same order:

```text
mate 1 h5f7
mate 0 -
error expected 4 to 6 fields, got 1
```

| Answer | Meaning |
|---|---|
| `cp SCORE MOVE` | Centipawns for the side to move, and its best move |
| `mate N MOVE` | The side to move mates in `N` moves, or is mated if `N` is negative |
| `mate 0 -` | The side to move is already checkmated |
| `cp 0 -` | Stalemate |
| `error MESSAGE` | That position couldn't be read. The others are still scored |

A score never depends on the other positions or on the number of threads. A
malformed first line, or input that ends early, ends the program with an error.

## How good is it?

Measured on 516 positions from 60 human games, against Stockfish at depth 15:

| Engine | Time per position | Average difference |
|---|---|---|
| This one, depth 3 | 0.5 ms | 121 centipawns |
| This one, depth 6 | 4.1 ms | 108 centipawns |
| Stockfish, depth 6 | 4.7 ms | 46 centipawns |

The differences are from 20 of the games, kept apart when fitting the units. The
times are on one thread of an M4 in Low Power Mode, and Stockfish's include
talking to it from Python. Searching deeper barely helps, so the evaluation is
what limits it.

Scoring 20 positions at once, about what the bot needs for one move's replies:

| Engine | 1 thread | 4 threads | 8 threads |
|---|---|---|---|
| This one, depth 3 | 10 ms | 3 ms | 3 ms |
| This one, depth 6 | 82 ms | 32 ms | 22 ms |
| Stockfish, depth 6, one process per thread | 87 ms | 39 ms | 32 ms |

## Code

| File | Contents |
|---|---|
| `src/rays.rs` | Attacks worked out square by square, used to build the tables |
| `src/bitboard.rs` | Attack tables, filled at compile time |
| `src/magic_factors.rs` | Magic numbers found by `examples/find_magics.rs` |
| `src/position.rs` | Board, FEN, making and unmaking moves, hashing |
| `src/movegen.rs` | Legal moves and perft |
| `src/eval.rs` | What a position is worth without looking ahead |
| `src/search.rs` | Looking ahead, and the table of positions already seen |
| `src/uci.rs` | The UCI commands |
| `src/batch.rs` | Scoring many positions across threads |
| `tests/perft.rs` | Move counts, hash and undo checks |
| `tests/search.rs` | Mates, draws, exchanges, limits |
| `tests/protocol.rs` | Both commands, run as a program |

## Credits

The code is original, but the ideas are well known:

- [Magic bitboards](https://www.chessprogramming.org/Magic_Bitboards), for
  looking up sliding attacks
- [Zobrist hashing](https://www.chessprogramming.org/Zobrist_Hashing)
- Search ideas from the Chess Programming Wiki:
  [principal variation search](https://www.chessprogramming.org/Principal_Variation_Search),
  [null move](https://www.chessprogramming.org/Null_Move_Pruning),
  [late move reductions](https://www.chessprogramming.org/Late_Move_Reductions),
  [futility pruning](https://www.chessprogramming.org/Futility_Pruning),
  [killer](https://www.chessprogramming.org/Killer_Heuristic) and
  [history](https://www.chessprogramming.org/History_Heuristic) moves, and
  [static exchange evaluation](https://www.chessprogramming.org/Static_Exchange_Evaluation)
- [Tapered evaluation](https://www.chessprogramming.org/Tapered_Eval). The values
  and piece-square tables are our own
- splitmix64, by Steele, Lea and Flood, for random numbers
- Test positions and counts from the Chess Programming Wiki's
  [perft results](https://www.chessprogramming.org/Perft_Results) and other
  published perft suites
