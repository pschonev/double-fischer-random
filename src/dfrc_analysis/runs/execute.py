import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import msgspec

from dfrc_analysis.analysis.analyzer import Report, analyse_boards
from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.analysis.engine import Evaluator
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisMode,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.positions.positions import build_dfrc_board, dfrc_to_chess960_uids
from dfrc_analysis.runs.layout import result_path, write_new
from dfrc_analysis.runs.manifest import RunManifest
from dfrc_analysis.runs.plan import done_ids, pending_ids, plan_chunks

logger = logging.getLogger(__name__)

ANALYZER_NAME = "local"


@dataclass(frozen=True)
class RunSettings:
    """How the engine was set up; recorded in every result file."""

    mode: AnalysisMode
    threads: int
    hash_size: int


@dataclass(frozen=True)
class SavedPosition:
    """A finished position: its id, root evaluation and tree size."""

    dfrc_id: int
    root: PositionAnalysis
    nodes: int


def _ignore(*_: object) -> None:
    return None


@dataclass(frozen=True)
class RunHooks:
    """Progress callbacks; the core runs without any of them set."""

    chunk_started: Callable[[int], object] = _ignore
    nodes_done: Report = _ignore
    position_saved: Callable[[SavedPosition], object] = _ignore


NO_HOOKS = RunHooks()


def count_nodes(node: PositionNode) -> int:
    """Number of nodes in a tree."""
    return 1 + sum(count_nodes(child) for child in node.children)


def save_position(
    results_dir: Path,
    dfrc_id: int,
    tree: PositionNode,
    meta: AnalysisMeta,
    settings: RunSettings,
    config_id: str,
) -> None:
    """Write one finished tree as a new result file; never overwrites."""
    white_id, black_id = dfrc_to_chess960_uids(dfrc_id)
    params = AnalysisParams(
        white_id=white_id,
        black_id=black_id,
        threads=settings.threads,
        hash=settings.hash_size,
        cfg_id=config_id,
    )
    data = AnalysisData(params, ANALYZER_NAME, tree, meta)
    write_new(result_path(results_dir, dfrc_id), msgspec.json.encode(data))


async def analyse_run(
    manifest: RunManifest,
    cfg: AnalysisConfig,
    evaluator: Evaluator,
    settings: RunSettings,
    results_dir: Path,
    timestamp: Callable[[], str],
    hooks: RunHooks = NO_HOOKS,
    packed_dir: Path | None = None,
) -> list[int]:
    """Analyse the manifest's positions that are neither saved nor packed, chunk by chunk; return the ids saved now."""
    results_dir.mkdir(parents=True, exist_ok=True)
    todo = pending_ids(manifest.ids, done_ids(results_dir, packed_dir))
    saved: list[int] = []
    for chunk in plan_chunks(todo, manifest.chunk_size):
        hooks.chunk_started(len(chunk))
        boards = [build_dfrc_board(*dfrc_to_chess960_uids(i)) for i in chunk]
        trees = await analyse_boards(evaluator, cfg, boards, hooks.nodes_done)
        meta = AnalysisMeta(
            engine=evaluator.name,
            config=cfg,
            mode=settings.mode,
            timestamp=timestamp(),
        )
        for dfrc_id, tree in zip(chunk, trees, strict=True):
            save_position(
                results_dir,
                dfrc_id,
                tree,
                meta,
                settings,
                manifest.config_id,
            )
            saved.append(dfrc_id)
            hooks.position_saved(
                SavedPosition(dfrc_id, tree.analysis, count_nodes(tree)),
            )
    return saved
