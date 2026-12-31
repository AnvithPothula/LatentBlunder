"""What the bot remembers about a player, kept as private notes on Lichess.

Only this account can see them. Each finished game against a human adds one line,
and the next game reads them back: someone who has beaten the bot is modelled as
stronger than their rating says, which also makes it gamble less on them.
"""

from __future__ import annotations

import re
from typing import Final, List, Protocol, Sequence
from urllib.parse import quote

import requests

__all__ = ["LichessNotes", "NotesApi", "describe_game", "rating_adjustment"]

NOTE_TIMEOUT_SECONDS: Final[float] = 3.0
"""Read while the bot's clock may be running, so never worth a long wait."""

EXPECTED_SCORE: Final[float] = 0.9
"""What the bot scores against a player who is as strong as their rating."""

ADJUSTMENT_PER_GAME: Final[float] = 100.0
MAX_ADJUSTMENT: Final[int] = 200

_NOTE: Final[re.Pattern[str]] = re.compile(r"^LatentBlunder: (won|drew|lost) .*\bgame (\w+)")
_SCORES: Final[dict[str, float]] = {"won": 1.0, "drew": 0.5, "lost": 0.0}


class NotesApi(Protocol):
    def read(self, user_id: str) -> List[str]: ...

    def add(self, user_id: str, text: str) -> None: ...


class LichessNotes:
    """``/api/user/{username}/note``, which berserk does not wrap."""

    def __init__(self, session: requests.Session, base_url: str = "https://lichess.org") -> None:
        self._session = session
        self._base_url = base_url

    def _url(self, user_id: str) -> str:
        return f"{self._base_url}/api/user/{quote(user_id, safe='')}/note"

    def read(self, user_id: str) -> List[str]:
        response = self._session.get(self._url(user_id), timeout=NOTE_TIMEOUT_SECONDS)
        response.raise_for_status()
        return [str(note.get("text", "")) for note in response.json()]

    def add(self, user_id: str, text: str) -> None:
        response = self._session.post(
            self._url(user_id), data={"text": text}, timeout=NOTE_TIMEOUT_SECONDS
        )
        response.raise_for_status()


def describe_game(result: str, colour: str, status: str, rating: int, game_id: str) -> str:
    """One note. ``result`` is the bot's: ``won``, ``drew`` or ``lost``."""
    return f"LatentBlunder: {result} as {colour} ({status}) when they were {rating}, game {game_id}"


def rating_adjustment(notes: Sequence[str]) -> int:
    """Rating points to add to a player, from the bot's own notes about them.

    An Elo-style update: a loss says much more than a win, because the bot is
    expected to win. Notes written by hand are ignored, and so are repeats.
    """
    games = {found[2]: _SCORES[found[1]] for note in notes if (found := _NOTE.match(note))}
    points = sum(ADJUSTMENT_PER_GAME * (EXPECTED_SCORE - score) for score in games.values())
    return round(max(-MAX_ADJUSTMENT, min(MAX_ADJUSTMENT, points)))
