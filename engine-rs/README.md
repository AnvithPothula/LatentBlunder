# engine-rs

LatentBlunder's own chess engine, written from scratch in Rust with no
dependencies. It isn't connected to the bot yet.

- [x] Move generation
- [ ] Search and evaluation
- [ ] UCI and batch scoring
- [ ] Connection to the bot
- [ ] Comparison with Stockfish

## Use

With [Rust](https://rustup.rs) installed, from this folder:

```bash
cargo run --release -- perft 6          # count move sequences from the start
cargo test                              # check the counts against known totals
```

`perft` also takes a position: `perft 5 "<FEN>"`.

## Code

| File | Contents |
|---|---|
| `src/rays.rs` | Attacks worked out square by square, used to build the tables |
| `src/bitboard.rs` | Attack tables, filled at compile time |
| `src/magic_factors.rs` | Magic numbers found by `examples/find_magics.rs` |
| `src/position.rs` | Board, FEN, making and unmaking moves, hashing |
| `src/movegen.rs` | Legal moves and perft |
| `tests/perft.rs` | Move counts, hash and undo checks |

## Credits

The code is original, but the ideas are well known:

- [Magic bitboards](https://www.chessprogramming.org/Magic_Bitboards), for
  looking up sliding attacks
- [Zobrist hashing](https://www.chessprogramming.org/Zobrist_Hashing)
- splitmix64, by Steele, Lea and Flood, for random numbers
- Test positions and counts from the Chess Programming Wiki's
  [perft results](https://www.chessprogramming.org/Perft_Results) and other
  published perft suites
