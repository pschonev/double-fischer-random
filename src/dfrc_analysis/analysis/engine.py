import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import chess
import chess.engine

logger = logging.getLogger(__name__)

INFO = chess.engine.INFO_SCORE | chess.engine.INFO_PV
EngineOptions = dict[str, int]


@dataclass(frozen=True)
class Candidate:
    """One multipv line: first move, White-POV score and the principal variation."""

    move: str
    cp: int | None
    mate: int | None
    pv: tuple[str, ...]


class Evaluator(ABC):
    """Engine boundary: ranked candidate moves for a board."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Engine identification recorded in the analysis metadata."""

    @abstractmethod
    async def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int,
    ) -> list[Candidate]:
        """Return up to `multipv` candidates, best first for the side to move."""

    @abstractmethod
    async def close(self) -> None:
        """Release engine resources."""


def extract_eval(score: chess.engine.PovScore) -> tuple[int | None, int | None]:
    """Return (centipawns, mate) of a score from White's point of view."""
    white = score.white()
    cp = white.score()
    return (cp, None) if cp is not None else (None, white.mate())


def candidate_from_info(info: chess.engine.InfoDict) -> Candidate:
    """Convert a python-chess info dict; raise RuntimeError if score or pv is missing."""
    score = info.get("score")
    pv = info.get("pv")
    if score is None or not pv:
        raise RuntimeError(f"engine returned a line without score or pv: {info}")
    cp, mate = extract_eval(score)
    return Candidate(move=pv[0].uci(), cp=cp, mate=mate, pv=tuple(m.uci() for m in pv))


@dataclass(frozen=True)
class StockfishEvaluator(Evaluator):
    """One UCI engine process; calls are serialised because UCI runs one search at a time."""

    engine: chess.engine.UciProtocol
    engine_name: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def name(self) -> str:
        return self.engine_name

    async def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int,
    ) -> list[Candidate]:
        async with self.lock:
            infos = await self.engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
                multipv=multipv,
                info=INFO,
            )
        return [candidate_from_info(info) for info in infos]

    async def close(self) -> None:
        await self.engine.quit()


async def open_stockfish(path: str, options: EngineOptions) -> StockfishEvaluator:
    """Start a UCI engine and apply `options`."""
    _, engine = await chess.engine.popen_uci(path)
    try:
        await engine.configure(options)
    except chess.engine.EngineError:
        await engine.quit()
        raise
    return StockfishEvaluator(engine, engine.id.get("name", path))


@dataclass(frozen=True)
class EnginePool(Evaluator):
    """Hands each call to a free evaluator; at most len(engines) calls run at once."""

    engines: tuple[Evaluator, ...]
    free: asyncio.Queue[Evaluator]

    @property
    def name(self) -> str:
        return self.engines[0].name

    async def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int,
    ) -> list[Candidate]:
        engine = await self.free.get()
        try:
            return await engine.analyse(board, depth, multipv)
        finally:
            self.free.put_nowait(engine)

    async def close(self) -> None:
        await asyncio.gather(*(engine.close() for engine in self.engines))


def pool_of(engines: Sequence[Evaluator]) -> EnginePool:
    """Build a pool over already opened evaluators."""
    if not engines:
        raise ValueError("a pool needs at least one engine")
    free: asyncio.Queue[Evaluator] = asyncio.Queue()
    for engine in engines:
        free.put_nowait(engine)
    return EnginePool(tuple(engines), free)


async def open_pool(path: str, options: EngineOptions, size: int) -> EnginePool:
    """Start `size` UCI engines; on a failed start the others are shut down."""
    opened = await asyncio.gather(
        *(open_stockfish(path, options) for _ in range(size)),
        return_exceptions=True,
    )
    engines = [e for e in opened if isinstance(e, StockfishEvaluator)]
    failures = [e for e in opened if isinstance(e, BaseException)]
    if failures:
        logger.error("Engine start failed; closing %d started engines", len(engines))
        await asyncio.gather(*(engine.close() for engine in engines))
        raise failures[0]
    return pool_of(engines)
