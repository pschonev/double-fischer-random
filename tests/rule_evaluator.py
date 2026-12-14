import asyncio
import zlib
from dataclasses import dataclass, field

import chess

from dfrc_analysis.analysis.engine import Candidate, Evaluator

PREFERRED_BOOST = 100_000


@dataclass(frozen=True)
class RuleEvaluator(Evaluator):
    """Deterministic Evaluator: the eval of a move is a pure function of the resulting position.

    cp = offset + a seeded hash of the position in [-spread, spread]; moves in `preferred`
    rank first for the side to move; `mate` replaces every score by that mate distance.
    """

    seed: int = 0
    spread: int = 100
    offset: int = 0
    mate: int | None = None
    preferred: frozenset[str] = frozenset()
    calls: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "rule-evaluator"

    async def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int,
    ) -> list[Candidate]:
        await asyncio.sleep(0)
        self.calls.append((board.epd(), depth, multipv))
        sign = 1 if board.turn == chess.WHITE else -1
        candidates = [self._candidate(board, move) for move in board.legal_moves]
        candidates.sort(key=lambda c: (-self._rank(c, sign), c.move))
        return candidates[:multipv]

    async def close(self) -> None:
        return None

    def _candidate(self, board: chess.Board, move: chess.Move) -> Candidate:
        uci = move.uci()
        if self.mate is not None:
            return Candidate(uci, None, self.mate, (uci,))
        after = board.copy(stack=False)
        after.push(move)
        return Candidate(uci, self._cp(after), None, (uci,))

    def _cp(self, board: chess.Board) -> int:
        if self.spread == 0:
            return self.offset
        key = zlib.crc32(f"{self.seed}|{board.epd()}".encode())
        return self.offset + key % (2 * self.spread + 1) - self.spread

    def _rank(self, candidate: Candidate, sign: int) -> int:
        boost = PREFERRED_BOOST if candidate.move in self.preferred else 0
        return sign * (candidate.cp or 0) + boost
