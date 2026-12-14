import logging
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from dfrc_analysis.runs.layout import dfrc_id_of, read_params, result_path

logger = logging.getLogger(__name__)

LEGACY_RUN = "legacy-xs"


@dataclass(frozen=True)
class FileMove:
    """One analysis file and the path it gets under the id convention."""

    source: Path
    target: Path
    dfrc_id: int


def plan_moves(sources: Iterable[Path], target_dir: Path) -> list[FileMove]:
    """Name each file by the DFRC id of its params; refuse existing or duplicate targets."""
    moves = []
    for path in sorted(sources):
        dfrc_id = dfrc_id_of(read_params(path))
        moves.append(FileMove(path, result_path(target_dir, dfrc_id), dfrc_id))
    claimed: dict[Path, Path] = {}
    for move in moves:
        if move.target.exists():
            raise FileExistsError(f"{move.target} exists (from {move.source})")
        if move.target in claimed:
            raise FileExistsError(
                f"{move.source} and {claimed[move.target]} both map to {move.target}",
            )
        claimed[move.target] = move.source
    return moves


def plan_migration(analysis_dir: Path) -> list[FileMove]:
    """Moves of every flat analysis file to `<analysis_dir>/legacy-xs/<id from params>.json`."""
    return plan_moves(analysis_dir.glob("*.json"), analysis_dir / LEGACY_RUN)


def apply_moves(moves: Iterable[FileMove], *, copy: bool) -> None:
    """Move or copy each file with unchanged content; refuse to overwrite and log each one."""
    for move in moves:
        move.target.parent.mkdir(parents=True, exist_ok=True)
        if move.target.exists():
            raise FileExistsError(move.target)
        if copy:
            shutil.copy2(move.source, move.target)
        else:
            move.source.rename(move.target)
        verb = "copied" if copy else "moved"
        logger.info("%s %s -> %s", verb, move.source, move.target)
