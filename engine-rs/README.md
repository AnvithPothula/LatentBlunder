# engine-rs

LatentBlunder's own chess engine, written from scratch in Rust with no
dependencies. It isn't connected to the bot yet.

- [x] Move generation
- [x] Search and evaluation
- [ ] UCI and batch scoring
- [ ] Connection to the bot
- [ ] Comparison with Stockfish

## Use

With [Rust](https://rustup.rs) installed, from this folder:

```bash
cargo run --release -- perft 6          # count move sequences from the start
cargo run --release -- search 8         # best line at each depth
cargo test                              # run every check
```

Both commands also take a position: `search 8 "<FEN>"`.

## How good is it?

Measured on 516 positions from 60 human games, against Stockfish at depth 15:

| Engine | Time per position | Average difference |
|---|---|---|
| This one, depth 3 | 0.5 ms | 121 centipawns |
| This one, depth 6 | 4.1 ms | 108 centipawns |
| Stockfish, depth 6 | 4.7 ms | 46 centipawns |

The differences are from 20 of the games, kept apart when fitting the units. The
times are on one thread of an M4 in Low Power Mode, and Stockfish's include
talking to it from Python. Searching deeper barely helps, so the evaluation is what limits it.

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
| `tests/perft.rs` | Move counts, hash and undo checks |
| `tests/search.rs` | Mates, draws, exchanges, limits |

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
