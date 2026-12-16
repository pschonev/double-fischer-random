from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from dfrc_analysis.analysis.packing import chunk_label, read_run
from dfrc_analysis.positions.siblings import (
    SYMMETRY_TYPES,
    SymmetryType,
    count_symmetry_types,
)
from dfrc_analysis.runs.manifest import RunManifest
from dfrc_analysis.runs.plan import done_ids
from dfrc_analysis.runs.store import Claim
from dfrc_analysis.sharpness.criteria import default_scorers, score
from dfrc_analysis.web.loader import load_tree, tree_from_data

TOP_COUNT = 5
SECONDS_PER_MINUTE = 60
SHARPNESS_SCORER = "line_traps"


@dataclass(frozen=True)
class RankedPosition:
    """A done position with its sharpness total."""

    dfrc_id: int
    white: str
    black: str
    total: float


@dataclass(frozen=True)
class RunStatus:
    """Progress of one run and its sharpest positions so far."""

    name: str
    config_id: str
    total: int
    done: int
    balanced: int
    top: tuple[RankedPosition, ...]
    by_type: tuple[tuple[SymmetryType, int, int], ...]  # (type, done, total)

    @property
    def remaining(self) -> int:
        return self.total - self.done

    @property
    def unbalanced(self) -> int:
        return self.done - self.balanced


def run_status(
    manifest: RunManifest,
    results_dir: Path,
    packed_dir: Path | None = None,
) -> RunStatus:
    """Count done (saved or packed) positions and rank them by their sharpness total."""
    scorer = next(s for s in default_scorers() if s.name == SHARPNESS_SCORER)
    finished = done_ids(results_dir, packed_dir)
    packed = {} if packed_dir is None else read_run(packed_dir, manifest.name)
    ranked: list[RankedPosition] = []
    balanced = 0
    for dfrc_id in manifest.ids:
        if dfrc_id not in finished:
            continue
        if dfrc_id in packed:
            tree = tree_from_data(packed[dfrc_id], str(dfrc_id), manifest.name)
        else:
            tree = load_tree(results_dir / f"{dfrc_id}.json")
        if not tree.root.children:
            continue
        balanced += 1
        total = score(scorer, tree).total
        if total is not None:
            ranked.append(RankedPosition(dfrc_id, tree.white, tree.black, total))
    ranked.sort(key=lambda p: p.total, reverse=True)
    done = finished & set(manifest.ids)
    total_by_type = count_symmetry_types(manifest.ids)
    done_by_type = count_symmetry_types(done)
    return RunStatus(
        manifest.name,
        manifest.config_id,
        len(manifest.ids),
        len(done),
        balanced,
        tuple(ranked[:TOP_COUNT]),
        tuple((t, done_by_type[t], total_by_type[t]) for t in SYMMETRY_TYPES),
    )


def format_type_counts(counts: dict[SymmetryType, int]) -> str:
    """Counts per symmetry type as one line."""
    return "  ".join(f"{kind} {counts[kind]}" for kind in SYMMETRY_TYPES)


def format_claims(claims: Sequence[Claim], now: datetime) -> str:
    """One line per claimed chunk with its worker and the time since the last heartbeat."""
    lines = [f"claimed chunks: {len(claims)}"]
    lines.extend(
        f"  chunk {chunk_label(c.chunk)}  {c.worker}  last heartbeat {_minutes(now - c.heartbeat)} min ago"
        for c in sorted(claims, key=lambda c: c.chunk)
    )
    return "\n".join(lines) + "\n"


def _minutes(age: timedelta) -> int:
    return int(age.total_seconds() // SECONDS_PER_MINUTE)


def format_status(status: RunStatus) -> str:
    """Plain-text report of a run."""
    lines = [
        f"run {status.name} (config {status.config_id})",
        f"total {status.total}  done {status.done}  remaining {status.remaining}",
        f"balanced {status.balanced}  unbalanced {status.unbalanced}",
        "by type (done/total): "
        + "  ".join(f"{kind} {done}/{total}" for kind, done, total in status.by_type),
    ]
    if status.top:
        lines.append(f"top {len(status.top)} by {SHARPNESS_SCORER} total:")
        lines.append(f"  {'id':>7}  {'white':<8}  {'black':<8}  total")
        lines.extend(
            f"  {p.dfrc_id:>7}  {p.white:<8}  {p.black:<8}  {p.total:.3f}"
            for p in status.top
        )
    return "\n".join(lines) + "\n"
