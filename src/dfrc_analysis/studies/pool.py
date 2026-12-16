import asyncio
import logging
import os
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import chess.engine
import uvloop

from dfrc_analysis.analysis.engine import EnginePool, StockfishEvaluator, open_pool

logger = logging.getLogger(__name__)

RESERVED_CPUS = 2
MATE_CP = 10_000


@dataclass(frozen=True)
class EngineSettings:
    """How to start the single-thread engine workers."""

    path: str
    workers: int
    hash_mb: int


def default_workers() -> int:
    """All cores but a few reserved for the system."""
    return max(1, (os.process_cpu_count() or 1) - RESERVED_CPUS)


def eval_cp(cp: int | None, mate: int | None) -> int:
    """White-POV score as centipawns, a mate counting as +-MATE_CP."""
    if mate is not None:
        return MATE_CP if mate > 0 else -MATE_CP
    if cp is None:
        raise ValueError("score has neither cp nor mate")
    return cp


async def close_quietly(pool: EnginePool) -> None:
    """Close the engines; a Ctrl-C may have terminated them already."""
    try:
        await pool.close()
    except chess.engine.EngineError:
        logger.warning("Engine was already terminated")


async def run_jobs_async[J, R](
    jobs: Sequence[J],
    work: Callable[[StockfishEvaluator, J], Awaitable[R]],
    on_result: Callable[[R], None],
    settings: EngineSettings,
) -> None:
    """Hand jobs in the given order to free engines; `on_result` sees each result as it finishes."""
    pool = await open_pool(
        settings.path,
        {"Threads": 1, "Hash": settings.hash_mb},
        min(settings.workers, len(jobs)),
    )
    engines = [e for e in pool.engines if isinstance(e, StockfishEvaluator)]
    queue = deque(jobs)

    async def worker(engine: StockfishEvaluator) -> None:
        while queue:
            on_result(await work(engine, queue.popleft()))

    try:
        async with asyncio.TaskGroup() as group:
            for engine in engines:
                group.create_task(worker(engine))
    finally:
        await close_quietly(pool)


def run_jobs[J, R](
    jobs: Sequence[J],
    work: Callable[[StockfishEvaluator, J], Awaitable[R]],
    on_result: Callable[[R], None],
    settings: EngineSettings,
) -> None:
    """Run all jobs on a pool of single-thread engines; returns at once if there are none."""
    if not jobs:
        return
    asyncio.run(
        run_jobs_async(jobs, work, on_result, settings),
        loop_factory=uvloop.new_event_loop,
    )
