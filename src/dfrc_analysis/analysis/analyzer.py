import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import chess
import chess.polyglot
import uvloop
from msgspec.structs import replace
from tqdm import tqdm

from dfrc_analysis.analysis.config import AnalysisConfig, load_config
from dfrc_analysis.analysis.engine import (
    Candidate,
    Evaluator,
    open_pool,
    open_stockfish,
)
from dfrc_analysis.analysis.results import (
    AnalysisMeta,
    AnalysisMode,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
    Terminal,
)
from dfrc_analysis.positions.positions import build_dfrc_board
from dfrc_analysis.utils import calculate_subtree_size

logger = logging.getLogger(__name__)

MIN_HASH_MB = 16

TableKey = tuple[int, int]
Report = Callable[[int], object]


@dataclass(frozen=True)
class SearchContext:
    """Shared state of one analysis run; `table` maps (zobrist hash, ply) to the node."""

    evaluator: Evaluator
    cfg: AnalysisConfig
    report: Report
    table: dict[TableKey, asyncio.Future[PositionNode]] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisRun:
    """Trees of one run, in input order, with how they were produced."""

    trees: list[PositionNode]
    meta: AnalysisMeta


def subtree_nodes(cfg: AnalysisConfig, ply: int) -> int:
    """Number of nodes in the unpruned subtree rooted at a node on `ply`."""
    if ply >= cfg.analysis_depth_ply:
        return 1
    return calculate_subtree_size(
        ply,
        cfg.analysis_depth_ply,
        tuple(cfg.num_top_moves_per_ply),
    )


def terminal_kind(board: chess.Board) -> Terminal | None:
    """Return why the game is over on `board`, or None if a legal move exists."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    return None


def is_pruned(cfg: AnalysisConfig, ply: int, best: Candidate) -> bool:
    """Whether a node with this own-search best line is not expanded."""
    if best.mate is not None:
        return True
    threshold = cfg.root_threshold if ply == 0 else cfg.prune_threshold
    return best.cp is not None and abs(best.cp) >= threshold


def unsearched() -> PositionAnalysis:
    """Own-search placeholder of a node that was not searched."""
    return PositionAnalysis(cpl=None, mate=None, pv=None)


async def analyse_tree(
    ctx: SearchContext,
    board: chess.Board,
    ply: int = 0,
    move: str = "root",
    parent_eval: PositionAnalysis | None = None,
) -> PositionNode:
    """Build the analysis tree below `board`, reusing nodes already searched at this ply."""
    terminal = terminal_kind(board)
    if terminal is not None:
        ctx.report(subtree_nodes(ctx.cfg, ply))
        return PositionNode(move, [], unsearched(), parent_eval, terminal)
    if ply >= ctx.cfg.analysis_depth_ply:
        ctx.report(1)
        return PositionNode(move, [], unsearched(), parent_eval)

    key = (chess.polyglot.zobrist_hash(board), ply)
    cached = ctx.table.get(key)
    if cached is not None:
        node = await asyncio.shield(cached)
        ctx.report(subtree_nodes(ctx.cfg, ply))
        return replace(node, move=move, parent_eval=parent_eval)

    future: asyncio.Future[PositionNode] = asyncio.get_running_loop().create_future()
    ctx.table[key] = future
    try:
        node = await _search_node(ctx, board, ply, move, parent_eval)
    except asyncio.CancelledError:
        future.cancel()
        raise
    except Exception as exc:
        future.set_exception(exc)
        future.exception()  # mark retrieved: waiters may not exist
        raise
    future.set_result(node)
    return node


async def _search_node(
    ctx: SearchContext,
    board: chess.Board,
    ply: int,
    move: str,
    parent_eval: PositionAnalysis | None,
) -> PositionNode:
    cfg = ctx.cfg
    width = cfg.num_top_moves_per_ply[ply]
    candidates = await ctx.evaluator.analyse(
        board,
        cfg.stockfish_depth_per_ply[ply],
        width,
    )
    if not candidates:
        raise RuntimeError(f"no candidates at ply {ply} for {board.fen()}")
    best = candidates[0]
    logger.debug(
        "ply %d %s -> %s (cp=%s mate=%s)",
        ply,
        move,
        best.move,
        best.cp,
        best.mate,
    )

    children: list[PositionNode] = []
    if not is_pruned(cfg, ply, best):
        children = list(
            await asyncio.gather(
                *(_expand(ctx, board, ply, candidate) for candidate in candidates),
            ),
        )
    skipped = (width - len(children)) * subtree_nodes(cfg, ply + 1)
    ctx.report(1 + skipped)
    return PositionNode(
        move=move,
        children=children,
        analysis=PositionAnalysis(cpl=best.cp, mate=best.mate, pv=list(best.pv)),
        parent_eval=parent_eval,
    )


async def _expand(
    ctx: SearchContext,
    board: chess.Board,
    ply: int,
    candidate: Candidate,
) -> PositionNode:
    child = board.copy(stack=False)
    child.push(child.parse_uci(candidate.move))
    eval_from_parent = PositionAnalysis(cpl=candidate.cp, mate=candidate.mate, pv=None)
    return await analyse_tree(ctx, child, ply + 1, candidate.move, eval_from_parent)


async def analyse_boards(
    evaluator: Evaluator,
    cfg: AnalysisConfig,
    boards: list[chess.Board],
    report: Report,
) -> list[PositionNode]:
    """Analyse every board concurrently, sharing one transposition table."""
    ctx = SearchContext(evaluator, cfg, report)
    return list(
        await asyncio.gather(
            *(analyse_tree(ctx, board.copy(stack=False)) for board in boards),
        ),
    )


async def open_evaluator(
    mode: AnalysisMode,
    engine_path: str,
    threads: int,
    hash_size: int,
) -> Evaluator:
    """Open one engine with all threads (single) or `threads` one-thread engines (batch).

    `hash_size` is the total budget in MB; batch mode splits it across its engines.
    """
    if mode == "single":
        return await open_stockfish(
            engine_path,
            {"Threads": threads, "Hash": hash_size},
        )
    return await open_pool(
        engine_path,
        {"Threads": 1, "Hash": max(MIN_HASH_MB, hash_size // threads)},
        threads,
    )


async def _run(
    boards: list[chess.Board],
    cfg: AnalysisConfig,
    mode: AnalysisMode,
    engine_path: str,
    threads: int,
    hash_size: int,
    timestamp: str,
) -> AnalysisRun:
    evaluator = await open_evaluator(mode, engine_path, threads, hash_size)
    try:
        with tqdm(
            total=subtree_nodes(cfg, 0) * len(boards),
            desc=f"Analyzing {len(boards)} positions",
            unit="node",
        ) as bar:
            trees = await analyse_boards(evaluator, cfg, boards, bar.update)
    finally:
        await evaluator.close()
    meta = AnalysisMeta(
        engine=evaluator.name,
        config=cfg,
        mode=mode,
        timestamp=timestamp,
    )
    return AnalysisRun(trees, meta)


def _run_sync(
    boards: list[chess.Board],
    cfg_id: str,
    mode: AnalysisMode,
    engine_path: str,
    threads: int,
    hash_size: int,
    timestamp: str,
    *,
    verbose: bool,
) -> AnalysisRun:
    logging.getLogger("chess.engine").setLevel(
        logging.DEBUG if verbose else logging.WARNING,
    )
    cfg = load_config(cfg_id)
    logger.info(
        "Analyzing %d positions (%s mode, %d threads)",
        len(boards),
        mode,
        threads,
    )
    return asyncio.run(
        _run(boards, cfg, mode, engine_path, threads, hash_size, timestamp),
        loop_factory=uvloop.new_event_loop,
    )


def analyse_dfrc_position(
    params: AnalysisParams,
    timestamp: str,
    engine_path: str = "stockfish",
    mode: AnalysisMode = "batch",
    *,
    verbose: bool = False,
) -> tuple[PositionNode, AnalysisMeta]:
    """Analyse one DFRC position; `params.threads` is the total engine thread budget."""
    board = build_dfrc_board(params.white_id, params.black_id)
    run = _run_sync(
        [board],
        params.cfg_id,
        mode,
        engine_path,
        params.threads,
        params.hash,
        timestamp,
        verbose=verbose,
    )
    return run.trees[0], run.meta


def analyse_dfrc_batch(
    positions: list[tuple[int, int]],
    cfg_id: str,
    threads: int,
    hash_size: int,
    timestamp: str,
    engine_path: str = "stockfish",
    mode: AnalysisMode = "batch",
    *,
    verbose: bool = False,
) -> AnalysisRun:
    """Analyse several (white_id, black_id) positions sharing one transposition table."""
    boards = [build_dfrc_board(white_id, black_id) for white_id, black_id in positions]
    return _run_sync(
        boards,
        cfg_id,
        mode,
        engine_path,
        threads,
        hash_size,
        timestamp,
        verbose=verbose,
    )
