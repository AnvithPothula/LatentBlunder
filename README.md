# LatentBlunder

A chess bot for [Lichess](https://lichess.org/@/LatentBlunder) built to make *humans* blunder.

Most chess engines look for the best move. LatentBlunder looks for the move that
*you*, at your rating, are most likely to answer badly. It predicts your replies
with a neural network trained on human games, and uses Stockfish to check that
the trap doesn't lose if you see through it.

<img src="https://lichess1.org/game/export/gif/black/yr81hUgr.gif" width="420" alt="Animated game: LatentBlunder, playing Black, wins with the Stafford Gambit">

*LatentBlunder (Black, 2101) plays the Stafford Gambit against another bot rated
2123 and wins by checkmate. [Replay it on Lichess](https://lichess.org/yr81hUgr/black).*

## Try it

- **Watch its games:** [lichess.org/@/LatentBlunder](https://lichess.org/@/LatentBlunder/all)
  has all of them, with no download or account needed.
- **Play it:** challenge [@LatentBlunder](https://lichess.org/@/LatentBlunder) to a
  blitz or rapid game. This only works while the bot is running, so check for the
  green "online" dot first.
- **Run it yourself:** see [Install](#install).

## What a trap looks like

<img src="docs/images/trap.svg" width="380" alt="Board after 21...Bxg3, with arrows for the two pawn captures">

This is move 21 of the game above. Black has just given up a bishop with
21...Bxg3. Asked about this position, the full search says:

| White's reply | Chance a 1500 plays it | Black's score after it |
|---|---|---|
| fxg3 (red) | 85% | **+7.3** |
| hxg3 (green) | 10% | -0.8 |

Black is slightly worse if White answers correctly, and winning if White plays
the move most humans would. The average is about +6, so the bot takes the bet.
In the real game, White found hxg3, then blundered three moves later.

## How it works

For each move against a human, the bot:

1. **Checks its opening books,** including one of gambits that score well at the
   opponent's rating.
2. **Thinks of two moves** that a player at the opponent's level would, or one
   when rushed. If every idea loses more than a pawn, it keeps thinking of others.
   It skips any that allow mate in one.
3. **Predicts the replies.** [Maia-3](https://github.com/CSSLab/maia3) gives the
   chance of each one at the opponent's rating.
4. **Scores each reply** with Stockfish and averages the scores by how likely
   each reply is. With time to spare it plays the likely lines on for up to two
   more of its own moves, so a trap can pay off later than the next reply.
5. **Applies a safety floor.** A move that loses too much against the best reply
   is thrown out. If they all do, it plays the one most likely to work on this
   opponent.
6. **Gambles by rating.** The weaker the opponent, the more it bets on a mistake.
   Against 1100 it gives up twice as much for a gamble as against 1900.
7. **Spends its clock** like a person: longer in quiet positions, quick in book
   and forced ones, and faster as time runs out.

When two moves are close, it prefers the one that leaves fewer safe replies. In 30,000 positions from
human games on Lichess, players blundered 22% of the time in quiet positions with
one or two safe replies, against 3% when they had five or more.

Other bots don't fall for traps, so against them it plays Stockfish's best move.

## Results

| | Games | Won | Drawn | Lost |
|---|---|---|---|---|
| Lichess, to 6 October 2026 | 202 | 140 | 38 | 24 |

198 of those games were against bots, so they don't show whether the psychology
works on people. The first two human games on beatable settings, on 30 December
2026, were losses ([one](https://lichess.org/FzFc9Jdt),
[two](https://lichess.org/Bk3luVTi)) that led to the current ones.

Against Maia-3 imitating players rated 1100, 1500 and 1900, the current settings
score 0.96 ± 0.02 over 150 games. Real players have done better than that: the
version that lost the second game scored 0.88 in the same test.

## How it was made

It was built from September 2026 onwards, and measured at each step. These were
the hardest problems:

- **Modelling strong players.** Maia-1 stops at 1900, and Maia-2 treats everyone
  above 2000 the same. Moving to Maia-3 fixed both.
- **A misleading score.** I trained a network to prefer trap moves, and it looked
  70% accurate. Always choosing the lower-ranked move scored 69%. That led to the
  arena, which plays full games and counts the opponent's mistakes instead.
- **Losing on time.** 11 of the 24 losses were on the clock. The causes were
  dropped connections, a stream that stayed open but stopped sending moves,
  repeated positions being treated as finished games, and the Mac going to sleep.
- **Traps against engines.** The bot threw away won games by betting on mistakes
  that other bots never make. It now plays them straight, and protects a
  winning position against everyone.
- **Being too strong, then too careless.** Against humans it now thinks of two
  moves a player at their level would, and gambles on the one likelier to go
  wrong for them. It never falls back on Stockfish's favourite move. With more
  time it thinks longer, and in a rush it trusts its first idea.
- **Attacks with nothing behind them.** The bonus for leaving few safe replies was
  so large that the bot made losing pawn pushes in the opening. The bonus is now
  small, and a gamble may cost about two pawns at most.

The [game reviews](docs/game_reviews), [gambit calibration](docs/GAMBIT_CALIBRATION.md)
and [research notes](docs/research/psychological-play.md) have the details.

## Tech stack

| Part | Used for |
|---|---|
| Python 3.13 | The bot and all its tools |
| [Stockfish 19](https://stockfishchess.org) | Scoring positions |
| [Maia-3 5M](https://github.com/CSSLab/maia3) on [PyTorch](https://pytorch.org) | Predicting human moves |
| [python-chess](https://python-chess.readthedocs.io) | Rules, opening books, talking to Stockfish |
| [berserk](https://github.com/lichess-org/berserk) | The Lichess API |
| pytest, mypy | Tests and type checks |
| Docker, systemd | Running it on a server |

## Install

You need [Python 3.13](https://www.python.org/downloads/), [Git](https://git-scm.com)
and [Stockfish](https://stockfishchess.org/download/). On a Mac with
[Homebrew](https://brew.sh):

```bash
brew install python@3.13 git stockfish
```

On other systems, put `stockfish` on your `PATH` or set `STOCKFISH_PATH` to it.
Then:

```bash
git clone https://github.com/AnvithPothula/LatentBlunder.git
cd LatentBlunder
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install git+https://github.com/CSSLab/maia3
maia3-cache --model maia3-5m
```

The last command downloads the Maia-3 weights.

### Try it without a Lichess account

This plays two short games against a simulated 1500 and counts its blunders:

```bash
python -m src.eval.arena --arms psych-capped --games 2 --plies 40 --workers 1
```

### Run it on Lichess

1. Make a new Lichess account that has never played a game.
2. [Upgrade it to a bot account](https://lichess.org/api#tag/Bot/operation/botAccountUpgrade).
   This can't be undone.
3. Create a token with the `bot:play` permission at
   [lichess.org/account/oauth/token](https://lichess.org/account/oauth/token).
4. Save it in a file called `.env`, which Git ignores:

   ```bash
   LICHESS_API_TOKEN=lip_your_token_here
   ```

5. Start the bot:

   ```bash
   python -m src.lichess.bot
   ```

By default it accepts blitz and rapid challenges from humans rated 1000 to 2000.

After each game against a human, it saves the result as a private note on that
player's Lichess profile, which only the bot's account can see. If they've beaten
it before, it treats them as stronger than their rating next time, by up to 200
points. Turn this off with `--no-notes`.

Add `--allow-bots --challenge-bots` to play bots too, or `--help` for every option.

To score replies on several Stockfish processes at once, set `STOCKFISH_WORKERS`:

```bash
STOCKFISH_WORKERS=4 python -m src.lichess.bot
```

On an Apple M4, 4 processes made the full-depth search 2.3x faster. The bot's own
settings gain little, though: 1.2x against humans and nothing against bots. The
default is 1, and there's no point going above the number of CPU cores.

### Run it on a server

`sudo deploy/setup_systemd.sh` builds the Docker image and installs it as a
service. It needs Debian or Ubuntu with Docker, and about 1 GB of free memory. The
script asks for the Lichess token the first time. Stop any other copy of the bot
first, because only one can run per account.

## Development

```bash
python -m pytest -q    # tests; needs Stockfish and Maia-3
mypy --strict src      # type checks
```

| Command | What it does |
|---|---|
| `python -m src.eval.arena` | Plays bot versions against Maia-3 and compares them |
| `python -m src.eval.game_review` | Reviews every game the account has played |
| `python -m src.eval.clinical_trials` | Tests whether pacing, narrow positions and traps work on humans |
| `python -m src.eval.live_analyzer` | Summarises the live game log |
| `python -m src.eval.search_profile` | Shows where each search spends its time, and what more Stockfish processes save |

| Folder | Contents |
|---|---|
| `src/engine` | Search, Stockfish and Maia-3 wrappers, opening books |
| `src/lichess` | Lichess connection, challenges, clock and pacing |
| `src/eval` | Arena, game review, statistics |
| `src/training` | Tools that build the opening books |
| `engine-rs` | An unfinished chess engine of its own, in Rust. It can search and evaluate. [Not used by the bot yet](engine-rs/README.md) |
| `docs` | Research notes and game reviews |

To change how strong it is against humans, edit `moves_considered` in
[`src/engine/bot_factory.py`](src/engine/bot_factory.py).

## AI use

Most of the code in this repository was written by AI coding assistants, mainly
Claude Code. I decided what to build and how everything should work, reviewed the
changes, tested everything by hand, and found and reported bugs that the AI then
fixed. Claude Code also found some bugs itself in a code audit I asked for, wrote
this README, and wrote the code in `engine-rs` to my plan.

## Credits

[Stockfish](https://stockfishchess.org) and [Maia-3](https://github.com/CSSLab/maia3)
do the hard thinking. The idea of steering by how dangerous a position is comes from
[Anderson, Kleinberg and Mullainathan](https://sendhil.org/wp-content/uploads/2019/08/Publication-13.pdf).
