"""The profiler must file each call under the right bucket, or its ceiling is fiction."""

from __future__ import annotations

from typing import Any, Dict, Optional

import chess

from src.engine.search import AdversarialSearcher
from src.eval.search_profile import LEAF, MAIA, OBJECTIVE, ROOT, SCAN, Stopwatch, is_middlegame, load_positions
from src.types import EngineEval, MoveDistribution, SearchConfig

LEVEL = EngineEval(centipawns=0, is_mate=False, mate_in=None, win_probability=0.5)


class FakeStockfish:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, board: chess.Board, depth: int = 1) -> EngineEval:
        self.calls += 1
        return LEVEL

    def analyse_root_moves(
        self, board: chess.Board, *, depth: int = 1, multipv: Optional[int] = None
    ) -> Dict[chess.Move, EngineEval]:
        self.calls += 1
        return {move: LEVEL for move in list(board.legal_moves)[:multipv]}


class FakeMaia:
    def predict_move_probabilities(self, board: chess.Board, **_: Any) -> MoveDistribution:
        moves = list(board.legal_moves)
        return MoveDistribution({move: 1.0 / len(moves) for move in moves})


def test_calls_are_filed_by_distance_from_the_root_and_replay_skips_the_engine() -> None:
    stockfish = FakeStockfish()
    watch = Stopwatch(stockfish, FakeMaia())  # type: ignore[arg-type]
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):  # a history, so depth is counted from the root and not from move 0
        board.push_uci(uci)
    config = SearchConfig(max_candidates=2, max_replies=3, narrow_path_weight=1.0)

    watch.start(len(board.move_stack))
    AdversarialSearcher(watch, watch, config=config).search(board)
    assert dict(watch.calls) == {ROOT: 1, OBJECTIVE: 2, LEAF: 6, SCAN: 2, MAIA: 2}

    watch.replay, stockfish.calls = True, 0
    watch.start(len(board.move_stack))
    AdversarialSearcher(watch, watch, config=config).search(board)
    assert dict(watch.calls) == {ROOT: 1, OBJECTIVE: 2, MAIA: 2}
    assert stockfish.calls == 3 and watch.missed == 0


def test_the_position_set_is_fifty_or_more_distinct_middlegames() -> None:
    boards = load_positions()
    assert len({board.fen() for board in boards}) == len(boards) >= 50
    assert all(is_middlegame(board) for board in boards)
