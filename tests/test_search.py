"""Tests for the opponent-bounded adversarial expectimax search.

Decision-rule tests drive the searcher with *scripted* evaluators: real engines
are non-deterministic across versions and hardware, and the point of these tests
is the arbitration logic, not Stockfish's opinion. Integration and performance
tests use the real engines.

Runs under pytest, or standalone with no test dependencies:

    python -m tests.test_search
"""

from __future__ import annotations

import logging
import math
import random
import time
from threading import Barrier
from typing import Any, Dict, List, Mapping, Optional, Tuple


import chess
import pytest

from src.config import MATE_SCORE_CP
from src.engine import EngineAnalysisError
from src.engine.cache import EvalCache, position_key
from src.engine.maia3_model import Maia3Evaluator
from src.engine.search import (
    AdversarialSearcher, blunder_potential, gambit_floor, selection_score,
    TerminalPositionError, truncate_distribution,
)
from src.engine.stockfish import StockfishEvaluator, StockfishPool
from src.types import (
    CandidateStats, EngineEval, MoveDistribution, SearchConfig, SearchResult, win_probability,
)

# A 2-ply search must fit comfortably inside a blitz move budget. Only the upper
# bound is asserted: a lower bound would fail the build for being fast, and the
# 1.5s figure in the brief is a target, not a requirement.
MAX_SEARCH_SECONDS = 3.0

ITALIAN_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
MIDDLEGAME_FEN = "r2q1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9"
# Black to move, Qxf7# threatened.
SCHOLARS_THREAT_FEN = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"


def _eval(centipawns: int) -> EngineEval:
    return EngineEval(centipawns, False, None, win_probability(centipawns))


def _child_fen(board: chess.Board, *ucis: str) -> str:
    child = board.copy()
    for uci in ucis:
        child.push(chess.Move.from_uci(uci))
    return child.fen()


class ScriptedEvaluator:
    """Stand-in for ``StockfishEvaluator`` with hand-written scores.

    Scores are White-relative, matching the real contract. Root moves not named
    in ``root_scores`` and positions not named in ``leaf_scores`` fall back to
    ``default_cp``, which is low enough that they never survive root filtering.
    """

    def __init__(
        self,
        root_scores: Mapping[str, int],
        leaf_scores: Mapping[str, int],
        *,
        default_cp: int = -900,
    ) -> None:
        self.root_scores = dict(root_scores)
        self.leaf_scores = dict(leaf_scores)
        self.default_cp = default_cp
        self.evaluate_calls = 0
        self.root_calls = 0

    def evaluate(self, board: chess.Board, depth: int = 12) -> EngineEval:
        self.evaluate_calls += 1
        return _eval(self.leaf_scores.get(board.fen(), self.default_cp))

    def analyse_root_moves(
        self, board: chess.Board, *, depth: int = 12, multipv: Optional[int] = None
    ) -> Dict[chess.Move, EngineEval]:
        self.root_calls += 1
        return {
            move: _eval(self.root_scores.get(move.uci(), self.default_cp))
            for move in board.legal_moves
        }


class ScriptedHumanModel:
    """Stand-in for ``Maia3Evaluator``; uniform over legal moves when unscripted."""

    def __init__(self, replies: Mapping[str, Mapping[str, float]]) -> None:
        self.replies = {fen: dict(moves) for fen, moves in replies.items()}
        self.calls = 0

    def predict_move_probabilities(
        self, board: chess.Board, *, temperature: Optional[float] = None,
        ratings: Optional[Tuple[int, int]] = None,
    ) -> MoveDistribution:
        self.calls += 1
        scripted = self.replies.get(board.fen())
        if scripted is None:
            legal = list(board.legal_moves)
            return MoveDistribution({move: 1.0 / len(legal) for move in legal})
        return MoveDistribution(
            {chess.Move.from_uci(uci): probability for uci, probability in scripted.items()}
        )


# --- pure helpers ----------------------------------------------------------


def test_truncate_distribution_respects_all_three_limits() -> None:
    moves = [chess.Move.from_uci(uci) for uci in ("e2e4", "d2d4", "g1f3", "b1c3", "a2a3")]
    distribution = MoveDistribution(dict(zip(moves, (0.50, 0.30, 0.15, 0.04, 0.01))))

    # target_mass: 0.50 + 0.30 + 0.15 = 0.95 crosses 0.92, so it stops there.
    by_mass = truncate_distribution(
        distribution, min_probability=0.0, target_mass=0.92, max_replies=99
    )
    assert set(by_mass.probabilities) == set(moves[:3])
    assert math.isclose(math.fsum(by_mass.probabilities.values()), 1.0, abs_tol=1e-9)
    assert math.isclose(by_mass[moves[0]], 0.50 / 0.95, abs_tol=1e-9)

    by_floor = truncate_distribution(
        distribution, min_probability=0.10, target_mass=1.0, max_replies=99
    )
    assert set(by_floor.probabilities) == set(moves[:3])

    by_width = truncate_distribution(
        distribution, min_probability=0.0, target_mass=1.0, max_replies=2
    )
    assert set(by_width.probabilities) == set(moves[:2])


def test_truncate_distribution_always_keeps_the_top_reply() -> None:
    """A very flat policy can put every reply under ``min_probability``."""
    moves = [chess.Move.from_uci(uci) for uci in ("e2e4", "d2d4", "g1f3", "b1c3")]
    flat = MoveDistribution({move: 0.25 for move in moves})
    kept = truncate_distribution(flat, min_probability=0.9, target_mass=0.92, max_replies=99)
    assert len(kept) == 1
    assert math.isclose(math.fsum(kept.probabilities.values()), 1.0, abs_tol=1e-9)


def test_eval_cache_evicts_least_recently_used() -> None:
    cache = EvalCache(max_size=2)
    board = chess.Board()
    keys = []
    for uci in ("e2e4", "d2d4", "g1f3"):
        child = board.copy()
        child.push(chess.Move.from_uci(uci))
        keys.append(position_key(child, 12))

    cache.put(keys[0], _eval(10))
    cache.put(keys[1], _eval(20))
    assert cache.get(keys[0]) is not None  # refreshes keys[0], so keys[1] is oldest
    cache.put(keys[2], _eval(30))

    assert cache.get(keys[1]) is None
    assert cache.get(keys[2]) is not None
    stats = cache.stats()
    assert stats.evictions == 1 and stats.size == 2 and 0.0 < stats.hit_rate < 1.0

    cache.clear()
    assert len(cache) == 0 and cache.stats().hits == 0


def test_cache_key_separates_depths_and_halfmove_clocks() -> None:
    board = chess.Board(MIDDLEGAME_FEN)
    assert position_key(board, 8) != position_key(board, 12)
    deeper = board.copy()
    deeper.halfmove_clock = 99
    assert position_key(board, 12) != position_key(deeper, 12)


# --- decision rules --------------------------------------------------------


def test_safety_filter_rejects_a_refutable_trap() -> None:
    """A trap with a huge expected payoff must lose to a sound, duller move.

    The refutation is deliberately invisible to the human model: Maia gives the
    losing reply 95% of the mass, so the 5% refutation is truncated away and the
    human-reply safety floor never sees it. Only the objective floor catches it.
    """
    board = chess.Board()
    after_sound = _child_fen(board, "e2e4")
    after_trap = _child_fen(board, "d2d4")

    evaluator = ScriptedEvaluator(
        root_scores={"e2e4": 50, "d2d4": 40},
        leaf_scores={
            after_sound: 50,
            _child_fen(board, "e2e4", "e7e5"): 50,
            _child_fen(board, "e2e4", "c7c5"): 50,
            # Objective value after d2d4: refuted, far past -tau.
            after_trap: -600,
            _child_fen(board, "d2d4", "g8f6"): 900,
            _child_fen(board, "d2d4", "d7d5"): -600,
        },
    )
    human = ScriptedHumanModel(
        {
            after_sound: {"e7e5": 0.6, "c7c5": 0.4},
            after_trap: {"g8f6": 0.95, "d7d5": 0.05},
        }
    )

    searcher = AdversarialSearcher(evaluator, human, config=SearchConfig(safety_threshold=180))
    result = searcher.search(board)

    assert result.move == chess.Move.from_uci("e2e4")
    assert not result.fallback_triggered
    assert not result.is_trap

    trap = next(c for c in result.candidates if c.move == chess.Move.from_uci("d2d4"))
    sound = next(c for c in result.candidates if c.move == chess.Move.from_uci("e2e4"))
    assert not trap.is_safe and sound.is_safe
    assert trap.expected_utility > sound.expected_utility, "the trap must be the tempting option"
    assert trap.worst_case >= -180, "truncation hid the refutation from the human-reply floor"
    assert trap.objective_score == -600, "the objective floor is what rejected it"


def test_engine_prefers_a_trap_over_a_dry_equal_line() -> None:
    """A slightly worse move that induces a 45% blunder beats the engine move."""
    board = chess.Board()
    dry = _child_fen(board, "e2e4")
    trap = _child_fen(board, "d2d4")

    evaluator = ScriptedEvaluator(
        root_scores={"e2e4": 30, "d2d4": -20},
        leaf_scores={
            dry: 30,
            _child_fen(board, "e2e4", "e7e5"): 30,
            _child_fen(board, "e2e4", "c7c5"): 30,
            trap: -20,
            _child_fen(board, "d2d4", "g8f6"): 400,  # the human blunder
            _child_fen(board, "d2d4", "d7d5"): -20,  # the correct reply
        },
    )
    human = ScriptedHumanModel(
        {
            dry: {"e7e5": 0.7, "c7c5": 0.3},
            trap: {"g8f6": 0.45, "d7d5": 0.55},
        }
    )

    searcher = AdversarialSearcher(evaluator, human)
    result = searcher.search(board)

    assert result.move == chess.Move.from_uci("d2d4")
    assert result.is_trap and not result.fallback_triggered

    chosen = next(c for c in result.candidates if c.move == result.move)
    assert chosen.is_safe
    # 0.45 * 400 + 0.55 * -20 = 169
    assert math.isclose(chosen.expected_utility, 169.0, abs_tol=1e-6)
    assert math.isclose(chosen.blunder_trap_delta, 189.0, abs_tol=1e-6)
    assert chosen.expected_utility > next(
        c.expected_utility for c in result.candidates if c.move == chess.Move.from_uci("e2e4")
    )


def test_fallback_when_every_candidate_is_unsafe() -> None:
    """A lost position: nothing clears -tau, so play Stockfish's move and don't crash."""
    board = chess.Board()
    losing = _child_fen(board, "e2e4")
    worse = _child_fen(board, "d2d4")

    evaluator = ScriptedEvaluator(
        root_scores={"e2e4": -400, "d2d4": -500},
        leaf_scores={
            losing: -400,
            _child_fen(board, "e2e4", "e7e5"): -400,
            worse: -500,
            _child_fen(board, "d2d4", "d7d5"): -500,
        },
        default_cp=-2000,
    )
    human = ScriptedHumanModel({losing: {"e7e5": 1.0}, worse: {"d7d5": 1.0}})

    result = AdversarialSearcher(evaluator, human).search(board)

    assert result.fallback_triggered
    assert result.move == chess.Move.from_uci("e2e4"), "must be Stockfish's top move"
    assert not result.is_trap
    assert result.candidates and not any(c.is_safe for c in result.candidates)


def test_mate_in_one_skips_the_expectimax_layer() -> None:
    # Back-rank mate: Ra8#.
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    evaluator = ScriptedEvaluator(root_scores={}, leaf_scores={})
    human = ScriptedHumanModel({})

    result = AdversarialSearcher(evaluator, human).search(board)

    assert board.san(result.move) == "Ra8#"
    assert result.nodes_evaluated == 0
    assert evaluator.root_calls == 0 and evaluator.evaluate_calls == 0 and human.calls == 0
    assert result.expected_utility == float(MATE_SCORE_CP)


def test_terminal_positions_raise_rather_than_return_a_move() -> None:
    evaluator = ScriptedEvaluator(root_scores={}, leaf_scores={})
    human = ScriptedHumanModel({})
    searcher = AdversarialSearcher(evaluator, human)

    for fen in (
        "7k/5QK1/8/8/8/8/8/8 b - - 0 1",  # checkmate
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",  # stalemate
        "7k/8/6K1/8/8/8/8/8 w - - 0 1",  # insufficient material
    ):
        try:
            searcher.search(chess.Board(fen))
        except TerminalPositionError:
            continue
        raise AssertionError(f"expected TerminalPositionError for {fen}")


def test_search_does_not_mutate_the_caller_board() -> None:
    board = chess.Board(MIDDLEGAME_FEN)
    before = board.fen()
    evaluator = ScriptedEvaluator(root_scores={"c4d5": 20}, leaf_scores={})
    AdversarialSearcher(evaluator, ScriptedHumanModel({})).search(board)
    assert board.fen() == before


def test_terminal_candidate_is_scored_without_engine_calls() -> None:
    """A candidate that ends the game needs no opponent model and no evaluation."""
    # King and knight against king and rook: Kxh2 removes the last mating
    # material and draws on the spot.
    board = chess.Board("7k/8/8/8/8/8/7r/1N4K1 w - - 0 1")
    evaluator = ScriptedEvaluator(root_scores={"g1h2": 0}, leaf_scores={})
    human = ScriptedHumanModel({})

    result = AdversarialSearcher(evaluator, human).search(board)

    assert board.san(result.move) == "Kxh2"
    assert result.expected_utility == 0.0
    assert result.nodes_evaluated == 0
    assert human.calls == 0, "no opponent model needed for a finished position"
    assert evaluator.evaluate_calls == 0, "terminal value is exact, not searched"

    candidate = result.candidates[0]
    assert candidate.worst_case == 0 and candidate.is_safe and not candidate.top_replies


# --- integration and performance -------------------------------------------


def test_integration_against_real_engines() -> None:
    with StockfishEvaluator() as stockfish, Maia3Evaluator(rating=1100) as maia:
        searcher = AdversarialSearcher(stockfish, maia)
        board = chess.Board(SCHOLARS_THREAT_FEN)
        result = searcher.search(board)

        assert result.move in set(board.legal_moves)
        assert result.candidates and result.nodes_evaluated > 0
        assert all(-MATE_SCORE_CP <= c.worst_case <= MATE_SCORE_CP for c in result.candidates)
        assert any(c.is_safe for c in result.candidates) or result.fallback_triggered
        print(f"    integration: {result.summary()}")


def test_two_ply_search_stays_within_the_time_budget() -> None:
    with StockfishEvaluator() as stockfish, Maia3Evaluator(rating=1100) as maia:
        searcher = AdversarialSearcher(stockfish, maia)
        # Warm the engines: first-call weight loading and backend init are not
        # part of per-move cost in a real game.
        searcher.search(chess.Board())

        timings: List[float] = []
        for fen in (ITALIAN_FEN, MIDDLEGAME_FEN, SCHOLARS_THREAT_FEN):
            started = time.perf_counter()
            result = searcher.search(chess.Board(fen))
            elapsed = time.perf_counter() - started
            timings.append(elapsed)
            print(f"    {elapsed:5.2f}s  {result.summary()}")
            assert elapsed < MAX_SEARCH_SECONDS, f"{fen} took {elapsed:.2f}s"

        assert max(timings) < MAX_SEARCH_SECONDS


def test_workers_score_replies_at_the_same_time_and_change_nothing_else() -> None:
    board = chess.Board()
    root = {"e2e4": 30, "d2d4": 20, "g1f3": 10}
    leaves = {
        _child_fen(board, first, reply.uci()): (ord(first[0]) * 7 + index * 31) % 160
        for first in root
        for index, reply in enumerate(chess.Board(_child_fen(board, first)).legal_moves)
    }
    leaves.update({_child_fen(board, first): score for first, score in root.items()})

    class Meeting(ScriptedEvaluator):
        """Every reply waits for a second one: one at a time, this times out."""

        def __init__(self) -> None:
            super().__init__(root, leaves)
            self.barrier = Barrier(2, timeout=5)

        def evaluate(self, board: chess.Board, depth: int = 12) -> EngineEval:
            if len(board.move_stack) == 2:
                self.barrier.wait()
            return super().evaluate(board, depth)

    config = SearchConfig(max_candidates=3, max_replies=4)
    alone = AdversarialSearcher(ScriptedEvaluator(root, leaves), ScriptedHumanModel({}), config=config)
    shared = AdversarialSearcher(Meeting(), ScriptedHumanModel({}), config=config, workers=4)
    expected, actual = alone.search(board), shared.search(board)

    assert expected.nodes_evaluated == 15
    assert (actual.move, actual.candidates, actual.nodes_evaluated) == (
        expected.move, expected.candidates, expected.nodes_evaluated,
    )


def test_a_failure_on_a_worker_still_ends_the_search() -> None:
    class Broken(ScriptedEvaluator):
        def evaluate(self, board: chess.Board, depth: int = 12) -> EngineEval:
            raise EngineAnalysisError("no score")

    searcher = AdversarialSearcher(Broken({}, {}), ScriptedHumanModel({}), workers=4)
    with pytest.raises(EngineAnalysisError):
        searcher.search(chess.Board())


def test_a_pool_search_with_real_engines_is_sound() -> None:
    config = SearchConfig(root_depth=8, leaf_depth=8)
    with StockfishPool(3) as pool, StockfishEvaluator() as judge, Maia3Evaluator(rating=1100) as maia:
        searcher = AdversarialSearcher(pool, maia, config=config, workers=3)
        for fen in (ITALIAN_FEN, MIDDLEGAME_FEN, SCHOLARS_THREAT_FEN):
            board = chess.Board(fen)
            result = searcher.search(board)
            assert result.move in board.legal_moves and board.fen() == fen
            for candidate in result.candidates:
                board.push(candidate.move)
                sign = -1 if board.turn == chess.WHITE else 1
                assert abs(sign * judge.evaluate(board, 8).centipawns - candidate.objective_score) < 150
                board.pop()


def test_cache_absorbs_repeated_searches() -> None:
    with StockfishEvaluator() as stockfish, Maia3Evaluator(rating=1100) as maia:
        searcher = AdversarialSearcher(stockfish, maia)
        board = chess.Board(ITALIAN_FEN)
        first = searcher.search(board)
        second = searcher.search(board)

        assert first.move == second.move
        assert searcher.cache.stats().hits > 0, "identical searches must hit the cache"
        assert second.duration_ms < first.duration_ms


def _main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    failures = 0
    for name, test in sorted(globals().items()):
        if not name.startswith("test_") or not callable(test):
            continue
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - standalone runner reports everything
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print("all green" if not failures else f"{failures} failing test(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())


def test_blunder_potential_counts_losing_replies() -> None:
    """beta is the share of the mover's legal replies that shed the threshold."""
    board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    legal = list(board.legal_moves)
    assert len(legal) > 3

    # Three replies hold; every other legal move drops a full rook.
    good = {move.uci(): 0 for move in legal[:3]}
    evaluator = ScriptedEvaluator(good, {}, default_cp=-500)
    scan = blunder_potential(evaluator, board, threshold=200, depth=6)

    assert scan.legal == len(legal)
    assert scan.beta == pytest.approx((len(legal) - 3) / len(legal))
    assert all(move not in scan.blunders for move in legal[:3])


def test_blunder_potential_is_zero_when_nothing_loses() -> None:
    """A position where every reply holds carries no danger at all."""
    board = chess.Board()
    evaluator = ScriptedEvaluator({}, {}, default_cp=0)
    assert blunder_potential(evaluator, board, threshold=200, depth=6).beta == 0.0


def test_a_raised_threshold_can_only_lower_beta() -> None:
    """Calling fewer moves blunders cannot make a position more dangerous."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1")
    legal = list(board.legal_moves)
    evaluator = ScriptedEvaluator({legal[0].uci(): 0}, {}, default_cp=-300)
    lenient = blunder_potential(evaluator, board, threshold=400, depth=6).beta
    strict = blunder_potential(evaluator, board, threshold=200, depth=6).beta
    assert lenient <= strict


def test_beta_only_moves_selection_when_it_is_weighted() -> None:
    """beta_weight of zero must reproduce the pre-Milestone-10 ranking exactly."""
    quiet = CandidateStats(
        move=chess.Move.from_uci("e2e4"), expected_utility=100.0, worst_case=0,
        objective_score=100, blunder_trap_delta=0.0, beta=0.0, blunder_mass=0.0,
        is_safe=True, top_replies=(),
    )
    sharp = CandidateStats(
        move=chess.Move.from_uci("d2d4"), expected_utility=90.0, worst_case=0,
        objective_score=90, blunder_trap_delta=0.0, beta=0.8, blunder_mass=0.5,
        is_safe=True, top_replies=(),
    )
    off = SearchConfig()
    assert selection_score(quiet, off) > selection_score(sharp, off)

    on = SearchConfig(beta_weight=300.0)
    assert selection_score(sharp, on) > selection_score(quiet, on)


# --- the gambit floor -------------------------------------------------------


def test_the_floor_is_static_until_lambda_is_set() -> None:
    """Off by default. Three previous interventions looked as reasonable."""
    off = SearchConfig()
    assert off.gambit_lambda == 0.0
    floor, gambit = gambit_floor(utility=900.0, objective_score=-150, settings=off)
    assert floor == off.safety_threshold and gambit is False


def test_a_surplus_lowers_the_floor_in_proportion() -> None:
    """The surplus is what expectimax expects to win from human error."""
    settings = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)
    # objective -200, utility +200 -> surplus 400 -> floor 100 + 200 = 300
    floor, gambit = gambit_floor(utility=200.0, objective_score=-200, settings=settings)
    assert floor == 300 and gambit is True


def test_the_hard_bottom_cannot_be_crossed_by_any_surplus() -> None:
    """However large the payout, a lost position stays lost."""
    settings = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)
    floor, gambit = gambit_floor(utility=100_000.0, objective_score=-50, settings=settings)
    assert floor == 400, "clamped to gambit_floor"
    assert gambit is True


def test_a_move_with_no_surplus_gets_no_relief() -> None:
    """Objectively bad and not expected to pay is simply bad."""
    settings = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)
    floor, gambit = gambit_floor(utility=-400.0, objective_score=-200, settings=settings)
    assert floor == 100 and gambit is False


def test_a_hard_bottom_above_the_soft_floor_is_refused() -> None:
    """gambit_floor is the looser of the two; inverting them would tighten."""
    with pytest.raises(ValueError):
        SearchConfig(safety_threshold=300, gambit_floor=100, gambit_lambda=0.5)
    with pytest.raises(ValueError):
        SearchConfig(gambit_lambda=-1.0)


def test_a_gambit_is_a_move_the_static_floor_would_have_vetoed() -> None:
    """End to end: the same candidate is unsafe statically and safe with lambda."""
    board = chess.Board()
    move = next(iter(board.legal_moves))
    strict = SearchConfig(safety_threshold=100)
    loose = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)

    def judge(settings: SearchConfig) -> CandidateStats:
        return AdversarialSearcher._build_stats(
            move, utility=300.0, worst=-250, objective_score=-250,
            replies=(), settings=settings,
        )

    assert judge(strict).is_safe is False, "a 250cp sacrifice fails a 100cp floor"
    relaxed = judge(loose)
    assert relaxed.is_safe is True and relaxed.is_gambit is True
    assert relaxed.floor_used == 375, "100 + 0.5 * (300 - -250) clamped by 400"


def test_a_move_that_clears_the_static_floor_is_not_a_gambit() -> None:
    """The flag must mean "the static floor would have vetoed this".

    Tying it to "the floor moved" instead marks nearly every move: any positive
    trap surplus slides the floor, and most moves have one. Measured at 375
    flags across 20 games before this was tightened.
    """
    board = chess.Board()
    move = next(iter(board.legal_moves))
    loose = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)

    comfortable = AdversarialSearcher._build_stats(
        move, utility=300.0, worst=50, objective_score=50, replies=(), settings=loose,
    )
    assert comfortable.is_safe is True
    assert comfortable.is_gambit is False, "a move that was never at risk is not a gambit"

    sacrificial = AdversarialSearcher._build_stats(
        move, utility=300.0, worst=-250, objective_score=-250, replies=(), settings=loose,
    )
    assert sacrificial.is_safe is True and sacrificial.is_gambit is True


def test_a_move_below_the_hard_bottom_is_never_a_gambit() -> None:
    """Failing both floors is not a gambit, it is a blunder."""
    board = chess.Board()
    move = next(iter(board.legal_moves))
    loose = SearchConfig(safety_threshold=100, gambit_lambda=0.5, gambit_floor=400)
    lost = AdversarialSearcher._build_stats(
        move, utility=200.0, worst=-900, objective_score=-900, replies=(), settings=loose,
    )
    assert lost.is_safe is False and lost.is_gambit is False



class _TopK:
    """Serves only the ``multipv`` best lines, as Stockfish does."""

    def __init__(self, scores: Mapping[str, int]) -> None:
        self.scores = scores
        self.asked: List[Optional[int]] = []

    def analyse_root_moves(
        self, board: chess.Board, *, depth: int = 12, multipv: Optional[int] = None
    ) -> Dict[chess.Move, EngineEval]:
        self.asked.append(multipv)
        ranked = sorted(board.legal_moves, key=lambda m: -self.scores.get(m.uci(), -300))
        return {m: _eval(self.scores.get(m.uci(), -300)) for m in ranked[:multipv]}


def test_safe_replies_count_near_the_top_and_cap_with_one_bounded_scan() -> None:
    from src.engine.search import safe_reply_count

    scores = {"e2e4": 30, "d2d4": 20, "g1f3": -25, "c2c4": -100}
    board = chess.Board()
    scan = _TopK(scores)
    assert safe_reply_count(scan, board, margin=50, cap=8, depth=6) == 2, "g1f3 is 55cp off"
    assert scan.asked == [8], "one scan, bounded at the cap rather than all 20 legal moves"
    assert safe_reply_count(_TopK(scores), board, margin=60, cap=2, depth=6) == 2, "capped"
    assert safe_reply_count(_TopK(scores), chess.Board("7k/8/8/8/8/8/8/6RK b - - 0 1"),
                            margin=50, cap=8, depth=6) >= 1


def test_the_narrow_path_term_is_off_by_default_and_only_reorders_when_weighted() -> None:
    def stats(uci: str, utility: float, safe_replies: int) -> CandidateStats:
        return CandidateStats(
            move=chess.Move.from_uci(uci), expected_utility=utility, worst_case=0,
            objective_score=int(utility), blunder_trap_delta=0.0, is_safe=True,
            top_replies=(), safe_replies=safe_replies,
        )

    easy, narrow = stats("e2e4", 100.0, 8), stats("d2d4", 80.0, 1)
    assert selection_score(easy, SearchConfig()) > selection_score(narrow, SearchConfig())
    weighted = SearchConfig(narrow_path_weight=10.0)
    assert selection_score(narrow, weighted) > selection_score(easy, weighted), "70cp of narrowness"


def test_a_forcing_move_earns_no_narrow_path_credit() -> None:
    """Checks and captures leave forced replies that humans play in a second."""
    from dataclasses import replace

    board = chess.Board("4k3/8/8/8/8/8/3q4/R3K3 w - - 0 1")
    evaluator = ScriptedEvaluator({"a1a8": 50, "a1a2": 0}, {}, default_cp=0)
    searcher = AdversarialSearcher(evaluator, ScriptedHumanModel({}))
    settings = replace(SearchConfig(max_candidates=2, root_margin=500), narrow_path_weight=10.0)
    check, _ = searcher._score_candidate(board, chess.Move.from_uci("a1a8"), chess.WHITE, settings)
    assert check.safe_replies == settings.safe_reply_cap, "a check is scored as wide open"



def test_a_won_position_is_not_traded_for_a_predicted_blunder() -> None:
    """Seen against 2000+ engines: +748 -> +49 for a TRAP worth +7584cp of utility."""
    from src.engine.search import keep_winning

    def stats(uci: str, objective: int, utility: float) -> CandidateStats:
        return CandidateStats(move=chess.Move.from_uci(uci), expected_utility=utility, worst_case=objective,
                              objective_score=objective, blunder_trap_delta=utility - objective,
                              is_safe=True, top_replies=())

    trap, solid = stats("e2e4", 49, 7584.0), stats("d2d4", 748, 760.0)
    assert [c.move.uci() for c in keep_winning([trap, solid], SearchConfig())] == ["d2d4"]

    mate, plus_six = stats("e2e4", 9990, 9990.0), stats("d2d4", 637, 9000.0)
    assert [c.move.uci() for c in keep_winning([plus_six, mate], SearchConfig())] == ["e2e4"], "keep the mate"

    level_trap, level = stats("e2e4", -100, 300.0), stats("d2d4", 50, 60.0)
    assert keep_winning([level_trap, level], SearchConfig()) == [level_trap, level], "undecided: traps stay"


def test_against_bots_the_search_plays_stockfishs_best_and_never_asks_the_human_model() -> None:
    """Projecting human error onto engines decided 8 of 13 board losses."""
    from src.types import EngineMode

    class NoHumans:
        def predict_move_probabilities(self, board: chess.Board) -> Any:
            raise AssertionError("objective mode consulted the human model")

    evaluator = ScriptedEvaluator({"e2e4": 30, "d2d4": 10, "g2g4": -200}, {}, default_cp=-300)
    searcher = AdversarialSearcher(evaluator, NoHumans())  # type: ignore[arg-type]
    result = searcher.search(chess.Board(), SearchConfig(mode=EngineMode.OPPONENT_BOT))
    assert result.move == chess.Move.from_uci("e2e4") and not result.is_trap and result.candidates == ()


def _one_reply(board: chess.Board, scores: Mapping[str, int]) -> Tuple[Dict[str, int], Dict[str, Dict[str, float]]]:
    """Leaf scores and replies for moves that are worth ``scores`` whatever is answered."""
    leaves: Dict[str, int] = {}
    replies: Dict[str, Dict[str, float]] = {}
    for uci, score in scores.items():
        child = board.copy()
        child.push_uci(uci)
        leaves[child.fen()] = leaves[_child_fen(child, "e7e5")] = score
        replies[child.fen()] = {"e7e5": 1.0}
    return leaves, replies


def test_moves_considered_limits_the_bot_to_what_a_human_near_the_opponent_would_see() -> None:
    """Strength follows the opponent's rating: the bot plays the best move it notices."""
    import random

    board = chess.Board()
    # Stockfish loves e2e4; this human never plays it.
    leaves, replies = _one_reply(board, {"a2a3": -20, "d2d4": 40})
    evaluator = ScriptedEvaluator(root_scores={"e2e4": 300}, leaf_scores=leaves)

    class Human(ScriptedHumanModel):
        asked: List[Tuple[int, int]] = []

        def predict_move_probabilities(  # type: ignore[no-untyped-def]
            self, board, *, temperature=None, ratings=None
        ):
            if ratings is not None:
                self.asked.append(ratings)
            return super().predict_move_probabilities(board, temperature=temperature)

    human = Human({**replies, board.fen(): {"a2a3": 0.5, "d2d4": 0.5}})

    def played(moves: float) -> List[str]:
        searcher = AdversarialSearcher(evaluator, human, opponent_rating=1200, rng=random.Random(0))
        config = SearchConfig(moves_considered=moves, strength_edge=200)
        return [searcher.search(board, config).move.uci() for _ in range(40)]

    one, many = played(1), played(20)
    assert set(one) == {"a2a3", "d2d4"}, "one glance is just a human move, good or bad"
    assert set(many) == {"d2d4"}, "with everything noticed, the best of it is played"
    assert set(human.asked) == {(1400, 1200)}


def test_a_second_idea_is_a_different_move_and_replaces_an_unsafe_first_one() -> None:
    """Live game FzFc9Jdt: one move noticed, scored -650cp, and played anyway."""
    import random

    board = chess.Board()

    def played(human_favourite: int, ideas: int) -> set[str]:
        leaves, replies = _one_reply(board, {"a2a3": human_favourite, "d2d4": 40})
        evaluator = ScriptedEvaluator(root_scores={}, leaf_scores=leaves)
        human = ScriptedHumanModel({**replies, board.fen(): {"a2a3": 0.9, "d2d4": 0.1}})
        searcher = AdversarialSearcher(evaluator, human, rng=random.Random(0))
        config = SearchConfig(moves_considered=ideas, safety_threshold=250)
        return {searcher.search(board, config).move.uci() for _ in range(40)}

    assert played(-650, ideas=2) == {"d2d4"}, "it can see the blunder and has something else"
    assert played(-650, ideas=1) == {"a2a3", "d2d4"}, "rushed, it goes with its first idea"

    only = chess.Board("k7/8/8/8/8/8/1q6/K7 w - - 0 1")  # Kxb2 is the only legal move
    evaluator = ScriptedEvaluator(root_scores={}, leaf_scores={}, default_cp=-600)
    human = ScriptedHumanModel({only.fen(): {"a1b2": 1.0}})
    result = AdversarialSearcher(evaluator, human).search(
        only, SearchConfig(moves_considered=2)
    )
    assert result.move.uci() == "a1b2", "with nothing else to see, it plays what it has"


def test_when_nothing_is_safe_it_plays_its_own_best_chance_not_stockfishs() -> None:
    """Both moves lose. Stockfish minds a2a3 less; this human mostly misses the
    refutation of d2d4, so that is the better try."""
    board = chess.Board()
    trap = board.copy()
    trap.push_uci("d2d4")
    evaluator = ScriptedEvaluator(
        root_scores={},
        leaf_scores={
            _child_fen(board, "a2a3"): -400, _child_fen(board, "d2d4"): -700,
            _child_fen(trap, "h7h6"): 100, _child_fen(trap, "e7e5"): -700,
        },
        default_cp=-400,
    )
    human = ScriptedHumanModel({
        board.fen(): {"a2a3": 0.5, "d2d4": 0.5}, trap.fen(): {"h7h6": 0.8, "e7e5": 0.2},
    })
    result = AdversarialSearcher(evaluator, human).search(board, SearchConfig(moves_considered=2))
    assert result.fallback_triggered and result.move.uci() == "d2d4"


def test_the_bot_never_allows_mate_in_one_while_it_has_another_move() -> None:
    """Live game FzFc9Jdt: 21...Rxg3 22.Qxc7#, chosen as the best chance in a lost position."""
    board = chess.Board("2k3rr/ppp2Q2/8/3P3p/7q/6N1/PP3PP1/2R2RK1 b - - 2 21")
    human = ScriptedHumanModel({board.fen(): {"g8g3": 0.98, "h4d8": 0.02}})
    evaluator = ScriptedEvaluator(root_scores={}, leaf_scores={}, default_cp=800)
    for ideas in (1, 2):
        searcher = AdversarialSearcher(evaluator, human)
        moves = {searcher.search(board, SearchConfig(moves_considered=ideas)).move.uci() for _ in range(20)}
        assert moves == {"h4d8"}, f"with {ideas} idea(s)"

    lost = ScriptedHumanModel({board.fen(): {"g8g3": 1.0}})
    result = AdversarialSearcher(evaluator, lost).search(board, SearchConfig(moves_considered=1))
    assert result.move.uci() == "g8g3", "with no other move in mind it still has to play"


def test_an_immediate_draw_does_not_count_as_a_narrow_path() -> None:
    """Zero safe replies ranked a repetition above a move that was better and played on."""
    board = chess.Board()
    for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():
        board.push_uci(uci)  # ...Ng8 repeats the start position a third time
    evaluator = ScriptedEvaluator(root_scores={"f6g8": 0, "e7e5": -20}, leaf_scores={}, default_cp=-20)
    result = AdversarialSearcher(evaluator, ScriptedHumanModel({})).search(
        board, SearchConfig(narrow_path_weight=10.0)
    )
    assert result.move.uci() != "f6g8", "Black is 20cp better and should not take the draw"


def _planner(human: Mapping[str, Mapping[str, float]], leaves: Mapping[str, int], default_cp: int = 0,
             roots: Optional[Mapping[str, int]] = None) -> AdversarialSearcher:
    return AdversarialSearcher(
        ScriptedEvaluator(roots or {}, leaves, default_cp=default_cp), ScriptedHumanModel(human),
        rng=random.Random(0),
    )


def test_it_keeps_thinking_while_every_idea_throws_something_away() -> None:
    """Live game Gy6PqcCi, 14...a5: both ideas lost three pawns and the sound move,
    which 8% of players would find, was never thought of."""
    board = chess.Board()

    def played(losing: int, margin: int) -> set[str]:
        leaves, replies = _one_reply(board, {"a2a3": losing, "h2h3": losing, "d2d4": 10})
        human = {**replies, board.fen(): {"a2a3": 0.6, "h2h3": 0.37, "d2d4": 0.03}}
        searcher = _planner(human, {**leaves, board.fen(): 20})
        config = SearchConfig(moves_considered=2, safety_threshold=350, rethink_margin=margin)
        return {searcher.search(board, config).move.uci() for _ in range(60)}

    assert "a2a3" in played(-280, margin=0), "this is the mistake"
    assert played(-280, margin=100) == {"d2d4"}
    assert "a2a3" in played(-60, margin=100), "a small mistake is what keeps it beatable"


def test_a_gamble_may_only_cost_so_much() -> None:
    """The payoff looks huge, but the attack has nothing behind it."""
    board = chess.Board()
    gamble = board.copy()
    gamble.push_uci("g2g4")
    leaves = {gamble.fen(): -280, _child_fen(gamble, "a7a6"): 900}
    human = {board.fen(): {"g2g4": 0.5, "d2d4": 0.5}, gamble.fen(): {"a7a6": 1.0}}

    def played(limit: int) -> str:
        config = SearchConfig(moves_considered=2, safety_threshold=350, sacrifice_limit=limit)
        return _planner(human, leaves).search(board, config).move.uci()

    assert played(0) == "g2g4"
    assert played(200) == "d2d4"


def test_a_trap_is_followed_past_the_first_reply() -> None:
    """After 1.e4 a6 nothing has happened yet; only the move after wins something."""
    board = chess.Board()
    quiet = board.copy()
    for uci in ("e2e4", "a7a6"):
        quiet.push_uci(uci)
    sprung = quiet.copy()
    sprung.push_uci("d2d4")
    human = {
        board.fen(): {"e2e4": 0.5, "h2h3": 0.5}, _child_fen(board, "e2e4"): {"a7a6": 1.0},
        sprung.fen(): {"h7h6": 1.0}, _child_fen(board, "h2h3"): {"a7a6": 1.0},
    }
    leaves = {_child_fen(sprung, "h7h6"): 400, _child_fen(board, "h2h3", "a7a6"): 10}

    def search(moves: int) -> SearchResult:
        config = SearchConfig(moves_considered=2, plan_moves=moves)
        return _planner(human, leaves, roots={"d2d4": 0}).search(board, config)

    assert search(0).move.uci() == "h2h3"
    ahead = search(1)
    assert ahead.move.uci() == "e2e4" and ahead.expected_utility == pytest.approx(400)


def test_capped_scores_keep_their_order() -> None:
    from src.engine.search import tempered

    scores = [-10000, -9998, -1500, -1000, -20, 0, 999, 1500, 9998, 10000]
    capped = [tempered(score, 1000) for score in scores]
    assert capped == sorted(capped) and len(set(capped)) == len(capped)
    assert max(capped) < 1100 and tempered(-20, 1000) == -20 and tempered(9000, 0) == 9000
