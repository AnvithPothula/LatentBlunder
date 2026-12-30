"""Where one search spends its time, and the most a faster leaf scorer could save.

Written to decide whether a faster leaf scorer was worth building; the answer was
a pool of Stockfish processes. Run from the repo root::

    python -m src.eval.search_profile --generate   # rebuild the position set
    python -m src.eval.search_profile
    python -m src.eval.search_profile --workers 8  # one Stockfish against a pool

Calls are sorted by how far below the root they are made, so the searcher itself
runs unmodified. The ceiling is measured, not only calculated: every search is
run again with its reply scores handed back from memory, at no cost.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import DefaultDict, Dict, Final, List, Optional, Sequence, Tuple

import chess

from src.engine.bot_factory import ARENA_SEARCH, for_humans
from src.engine.maia3_model import Maia3Evaluator
from src.engine.search import AdversarialSearcher
from src.engine.stockfish import StockfishEvaluator, StockfishPool
from src.types import EngineEval, EngineMode, MoveDistribution, SearchConfig

POSITIONS: Final[Path] = Path(__file__).with_name("profile_positions.txt")
"""One game per line, as UCI moves from the start. Maia-3 reads the last seven
positions, so a bare FEN would undercount its cost."""

RATING: Final[int] = 1500

CONFIGS: Final[Dict[str, SearchConfig]] = {
    "default": SearchConfig(),
    "arena": ARENA_SEARCH,
    "live-human": for_humans(SearchConfig()),
    "live-bot": replace(SearchConfig(), mode=EngineMode.OPPONENT_BOT),
}

ROOT, OBJECTIVE, LEAF, SCAN, MAIA = "root scan", "objective", "leaves", "reply scans", "maia"
BUCKETS: Final[Tuple[str, ...]] = (MAIA, ROOT, OBJECTIVE, LEAF, SCAN)
REPLACEABLE: Final[Tuple[str, ...]] = (LEAF, SCAN)
"""What a second engine could score. The root scan and objective must stay Stockfish's."""

Memo = Dict[Tuple[str, str, int, int], Dict[chess.Move, EngineEval]]


class Stopwatch:
    """Both evaluators of a search, timed. With ``replay`` set, replaceable calls
    are answered from ``memo`` instead of the engine."""

    def __init__(self, stockfish: StockfishEvaluator, maia: Maia3Evaluator) -> None:
        self._stockfish, self._maia = stockfish, maia
        self.memo: Memo = {}
        self.replay = False
        self.start(0)

    def start(self, root_ply: int) -> None:
        self._root_ply = root_ply
        self.seconds: DefaultDict[str, float] = defaultdict(float)
        self.calls: DefaultDict[str, int] = defaultdict(int)
        self.missed = 0

    def _depth_below_root(self, board: chess.Board) -> int:
        return len(board.move_stack) - self._root_ply

    def _scores(
        self, bucket: str, board: chess.Board, depth: int, multipv: int
    ) -> Dict[chess.Move, EngineEval]:
        key = (bucket, board.fen(), depth, multipv)
        if self.replay and bucket in REPLACEABLE:
            if key in self.memo:
                return self.memo[key]
            self.missed += 1
        started = time.perf_counter()
        scores = (
            self._stockfish.analyse_root_moves(board, depth=depth, multipv=multipv) if multipv
            else {chess.Move.null(): self._stockfish.evaluate(board, depth)}
        )
        self.seconds[bucket] += time.perf_counter() - started
        self.calls[bucket] += 1
        if bucket in REPLACEABLE:
            self.memo[key] = scores
        return scores

    def evaluate(self, board: chess.Board, depth: int = 12) -> EngineEval:
        bucket = LEAF if self._depth_below_root(board) == 2 else OBJECTIVE
        return self._scores(bucket, board, depth, 0)[chess.Move.null()]

    def analyse_root_moves(
        self, board: chess.Board, *, depth: int = 12, multipv: Optional[int] = None
    ) -> Dict[chess.Move, EngineEval]:
        bucket = SCAN if self._depth_below_root(board) else ROOT
        return self._scores(bucket, board, depth, multipv or board.legal_moves.count())

    def predict_move_probabilities(
        self, board: chess.Board, *, temperature: Optional[float] = None,
        ratings: Optional[Tuple[int, int]] = None,
    ) -> MoveDistribution:
        started = time.perf_counter()
        try:
            return self._maia.predict_move_probabilities(board, temperature=temperature, ratings=ratings)
        finally:
            self.seconds[MAIA] += time.perf_counter() - started
            self.calls[MAIA] += 1


def is_middlegame(board: chess.Board) -> bool:
    """Undecided on material terms: both sides still have three or more pieces."""
    pieces = [
        sum(len(board.pieces(kind, color)) for kind in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
        for color in chess.COLORS
    ]
    return min(pieces) >= 3 and board.legal_moves.count() > 1 and not board.is_game_over(claim_draw=True)


def generate(count: int) -> None:
    """One position from each of ``count`` Maia-3 self-play games, 1100 to 2300."""
    rng = random.Random(0)
    lines: List[str] = []
    with StockfishEvaluator() as stockfish, Maia3Evaluator(RATING) as maia:
        while len(lines) < count:
            rating = rng.randrange(1100, 2301, 100)
            board, target = chess.Board(), rng.randint(20, 60)
            while len(board.move_stack) < target and not board.is_game_over(claim_draw=True):
                policy = maia.predict_move_probabilities(board, ratings=(rating, rating)).probabilities
                board.push(rng.choices(list(policy), weights=list(policy.values()))[0])
            if (
                len(board.move_stack) == target and is_middlegame(board)
                and AdversarialSearcher._find_mate_in_one(board) is None
                and abs(stockfish.evaluate(board, 12).centipawns) <= 500
            ):
                lines.append(" ".join(move.uci() for move in board.move_stack))
    POSITIONS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_positions(path: Path = POSITIONS) -> List[chess.Board]:
    boards: List[chess.Board] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        board = chess.Board()
        for uci in line.split():
            board.push_uci(uci)
        boards.append(board)
    return boards


def profile(name: str, boards: Sequence[chess.Board], maia: Maia3Evaluator, passes: int) -> None:
    config = CONFIGS[name]
    totals: List[float] = []
    free_totals: List[float] = []
    seconds: DefaultDict[str, float] = defaultdict(float)
    calls: DefaultDict[str, int] = defaultdict(int)
    missed = 0
    memo: Memo = {}
    for run in range(passes):
        for replay in (False, True):
            # A fresh process per run: a warm hash would make the second one cheap.
            with StockfishEvaluator() as stockfish:
                watch = Stopwatch(stockfish, maia)
                watch.memo, watch.replay = memo, replay
                AdversarialSearcher(watch, watch).search(chess.Board())
                for index, board in enumerate(boards):
                    # The live profile draws its moves at random: same draws both runs.
                    searcher = AdversarialSearcher(
                        watch, watch, config=config, opponent_rating=RATING,
                        rng=random.Random(1000 * run + index),
                    )
                    watch.start(len(board.move_stack))
                    started = time.perf_counter()
                    searcher.search(board)
                    elapsed = time.perf_counter() - started
                    (free_totals if replay else totals).append(elapsed)
                    if replay:
                        missed += watch.missed
                        continue
                    for bucket in BUCKETS:
                        seconds[bucket] += watch.seconds[bucket]
                        calls[bucket] += watch.calls[bucket]

    searches, total = len(totals), sum(totals)
    seconds["python"] = total - sum(seconds.values())
    print(f"\n{name}: {searches} searches, mean {1000 * total / searches:.1f}ms, "
          f"median {1000 * statistics.median(totals):.1f}ms, max {1000 * max(totals):.1f}ms")
    for bucket in (*BUCKETS, "python"):
        print(f"  {bucket:12s} {1000 * seconds[bucket] / searches:8.2f}ms {seconds[bucket] / total:6.1%}"
              f"  {calls[bucket] / searches:5.1f} calls")
    leaves_free = total / (total - seconds[LEAF])
    both_free = total / (total - seconds[LEAF] - seconds[SCAN])
    recheck = searches * seconds[LEAF] / calls[LEAF] if calls[LEAF] else 0.0
    with_recheck = total / (total - seconds[LEAF] - seconds[SCAN] + recheck)
    print(f"  ceiling: leaves free {leaves_free:.2f}x, leaves+scans free {both_free:.2f}x, "
          f"plus one Stockfish recheck {with_recheck:.2f}x")
    size = len(boards)
    per_pass = [
        f"{sum(totals[i:i + size]) / sum(free_totals[i:i + size]):.2f}x" for i in range(0, searches, size)
    ]
    print(f"  measured with both free: {total / sum(free_totals):.2f}x (by pass: {', '.join(per_pass)}; "
          f"{missed} calls had no stored score and ran for real)", flush=True)


def compare(name: str, boards: Sequence[chess.Board], maia: Maia3Evaluator, passes: int, workers: int) -> None:
    """Whole-search time with one Stockfish and with a pool, on the same positions."""
    times: Tuple[List[float], List[float]] = ([], [])
    same_move = 0
    drift: List[float] = []
    for run in range(passes):
        with StockfishPool(1) as single, StockfishPool(workers) as pool:
            searchers = [
                AdversarialSearcher(single, maia, config=CONFIGS[name], opponent_rating=RATING),
                AdversarialSearcher(pool, maia, config=CONFIGS[name], opponent_rating=RATING, workers=workers),
            ]
            for searcher in searchers:
                searcher.search(chess.Board())
            for index, board in enumerate(boards):
                results = {}
                # Take turns going first, so neither gains from a warmer machine.
                for arm in ((0, 1), (1, 0))[(index + run) % 2]:
                    searchers[arm].cache.clear()
                    searchers[arm]._rng = random.Random(1000 * run + index)
                    started = time.perf_counter()
                    results[arm] = searchers[arm].search(board)
                    times[arm].append(time.perf_counter() - started)
                same_move += results[0].move == results[1].move
                utilities = {c.move: c.expected_utility for c in results[0].candidates}
                drift += [
                    abs(utilities[c.move] - c.expected_utility)
                    for c in results[1].candidates if c.move in utilities
                ]
    one, many = (1000 * statistics.fmean(arm) for arm in times)
    worst = [1000 * max(arm) for arm in times]
    print(f"{name}: 1 process {one:.1f}ms, {workers} processes {many:.1f}ms = {one / many:.2f}x; "
          f"slowest {worst[0]:.0f}ms -> {worst[1]:.0f}ms; same move {same_move}/{len(times[0])}; "
          f"median utility change {statistics.median(drift) if drift else 0.0:.0f}cp", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="rebuild the position set and exit")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--config", choices=list(CONFIGS), action="append")
    parser.add_argument("--workers", type=int, help="compare one Stockfish with a pool of this many")
    args = parser.parse_args(argv)
    if args.generate:
        generate(args.count)
        return 0
    boards = load_positions()
    with Maia3Evaluator(RATING) as maia:
        for name in args.config or list(CONFIGS):
            if args.workers:
                compare(name, boards, maia, args.passes, args.workers)
            else:
                profile(name, boards, maia, args.passes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
