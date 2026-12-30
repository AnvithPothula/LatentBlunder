"""Stockfish wrapper producing objective, White-relative evaluations."""

from __future__ import annotations

import atexit
import logging
from concurrent.futures import CancelledError
from contextlib import ExitStack
from pathlib import Path
from queue import SimpleQueue
from types import TracebackType
from typing import Callable, Dict, List, Optional, Type, TypeVar

import chess
import chess.engine

from src import config
from src.engine import EngineAnalysisError, EngineInitializationError
from src.types import EngineEval

__all__ = ["StockfishEvaluator", "StockfishPool"]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class StockfishEvaluator:
    """Fixed-depth ground-truth evaluation from a persistent Stockfish process.

    Sign convention: every :class:`~src.types.EngineEval` returned is **White
    relative** -- positive favours White whether it is White or Black to move.
    UCI engines report scores relative to the side to move, so the flip happens
    here (via ``PovScore.white()``) and nowhere else in the codebase.

    The process is long-lived; construct once and reuse across a search. Use as
    a context manager, or call :meth:`close` explicitly, so the child process is
    never orphaned::

        with StockfishEvaluator() as sf:
            evaluation = sf.evaluate(board, depth=16)
    """

    def __init__(
        self,
        binary: Optional[Path] = None,
        *,
        threads: int = config.STOCKFISH_THREADS,
        hash_mb: int = config.STOCKFISH_HASH_MB,
        timeout: float = config.ENGINE_STARTUP_TIMEOUT,
    ) -> None:
        self._path = binary if binary is not None else config.stockfish_binary()
        self._options = {"Threads": threads, "Hash": hash_mb}
        self._timeout = timeout
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._engine = self._spawn()
        atexit.register(self.close)

    def _spawn(self) -> chess.engine.SimpleEngine:
        """A started and configured Stockfish process, or none at all."""
        try:
            engine = chess.engine.SimpleEngine.popen_uci(str(self._path), timeout=self._timeout)
        except (OSError, chess.engine.EngineError, TimeoutError) as exc:
            raise EngineInitializationError(f"Could not start Stockfish at {self._path}: {exc}") from exc
        try:
            engine.configure(self._options)
        except (chess.engine.EngineError, TimeoutError, CancelledError) as exc:
            engine.close()
            raise EngineInitializationError(f"Could not configure Stockfish: {exc}") from exc
        return engine

    def _analyse(self, board: chess.Board, depth: int, multipv: int) -> List[chess.engine.InfoDict]:
        """One analysis, restarting a dead engine once.

        The process is shared by every game, so without the restart one crash
        resigned the current game and every game after it.
        """
        for retried in (False, True):
            engine = self._require_engine()
            try:
                return engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
            except (chess.engine.EngineTerminatedError, CancelledError) as exc:
                # CancelledError is how python-chess reports a death mid-search.
                # A different (or no) engine now means close() ended this one.
                if retried or self._engine is not engine:
                    raise EngineAnalysisError(f"Stockfish died on {board.fen()}: {exc}") from exc
                logger.warning("stockfish: engine died (%s), restarting it", exc)
                engine.close()
                self._engine = self._spawn()
            except (chess.engine.EngineError, TimeoutError) as exc:
                raise EngineAnalysisError(f"Stockfish failed on {board.fen()}: {exc}") from exc
        raise AssertionError("unreachable")

    def evaluate(self, board: chess.Board, depth: int = config.DEFAULT_STOCKFISH_DEPTH) -> EngineEval:
        """Search ``board`` to ``depth`` and return the White-relative evaluation."""
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        infos = self._analyse(board, depth, multipv=1)
        score = infos[0].get("score") if infos else None
        if score is None:
            raise EngineAnalysisError(f"Stockfish returned no score for {board.fen()}")
        return EngineEval.from_pov_score(score)

    def analyse_root_moves(
        self,
        board: chess.Board,
        *,
        depth: int = config.DEFAULT_STOCKFISH_DEPTH,
        multipv: Optional[int] = None,
    ) -> Dict[chess.Move, EngineEval]:
        """Score every legal move of ``board`` in a single MultiPV search.

        One MultiPV search shares its tree across all root moves, so this is far
        cheaper than evaluating each child separately -- but MultiPV cost grows
        steeply with depth, since Stockfish may not prune root moves away. Keep
        the depth here below the depth used for individual leaf evaluations.

        Returns White-relative evaluations keyed by root move. Each score is the
        minimax value of the resulting position, not a static evaluation.
        """
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise EngineAnalysisError(f"No legal moves to analyse in {board.fen()}")
        lines = multipv if multipv is not None else len(legal_moves)
        infos = self._analyse(board, depth, multipv=lines)

        scored: Dict[chess.Move, EngineEval] = {}
        for info in infos:
            pv = info.get("pv")
            score = info.get("score")
            if not pv or score is None:
                continue
            scored[pv[0]] = EngineEval.from_pov_score(score)

        if not scored:
            raise EngineAnalysisError(f"Stockfish MultiPV returned no scored moves for {board.fen()}")
        return scored

    def close(self) -> None:
        """Terminate the engine process. Idempotent and safe to call from atexit."""
        engine, self._engine = self._engine, None
        if engine is None:
            return
        atexit.unregister(self.close)
        try:
            engine.quit()
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError, TimeoutError):
            pass  # Fall through to close(), which kills the transport outright.
        finally:
            engine.close()

    def _require_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            raise EngineAnalysisError("StockfishEvaluator has been closed")
        return self._engine

    def __enter__(self) -> StockfishEvaluator:
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort safety net
        try:
            self.close()
        except Exception:
            pass


class StockfishPool:
    """Several Stockfish processes behind the interface of one, safe across threads.

    Each call borrows an idle process and waits if there is none. A process that
    dies is restarted by its own :class:`StockfishEvaluator`. The hash is split
    between them, so a pool uses the memory of a single process.

    Which process scores a position depends on timing, and each remembers what it
    has searched, so scores can differ slightly between two identical runs.
    """

    def __init__(self, workers: int) -> None:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        self._idle: SimpleQueue[StockfishEvaluator] = SimpleQueue()
        with ExitStack() as stack:  # closes the ones that started if a later one does not
            for _ in range(workers):
                self._idle.put(stack.enter_context(
                    StockfishEvaluator(hash_mb=max(1, config.STOCKFISH_HASH_MB // workers))
                ))
            self._processes = stack.pop_all()

    def _borrow(self, call: Callable[[StockfishEvaluator], _T]) -> _T:
        stockfish = self._idle.get()
        try:
            return call(stockfish)
        finally:
            self._idle.put(stockfish)

    def evaluate(self, board: chess.Board, depth: int = config.DEFAULT_STOCKFISH_DEPTH) -> EngineEval:
        return self._borrow(lambda stockfish: stockfish.evaluate(board, depth))

    def analyse_root_moves(
        self,
        board: chess.Board,
        *,
        depth: int = config.DEFAULT_STOCKFISH_DEPTH,
        multipv: Optional[int] = None,
    ) -> Dict[chess.Move, EngineEval]:
        return self._borrow(
            lambda stockfish: stockfish.analyse_root_moves(board, depth=depth, multipv=multipv)
        )

    def close(self) -> None:
        """Terminate every process. Idempotent."""
        self._processes.close()

    def __enter__(self) -> StockfishPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
