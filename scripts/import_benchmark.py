"""Import the engine benchmark repeats as four runs (analysis/bench-2026-12-14-<variant>/)."""

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

from dfrc_analysis.runs.layout import ANALYSIS_DIR, RUNS_DIR
from dfrc_analysis.runs.legacy import FileMove, apply_moves, plan_moves
from dfrc_analysis.runs.manifest import (
    RunManifest,
    manifest_path,
    write_manifest,
)

logger = logging.getLogger(__name__)

BENCH_DIR = Path("/tmp/sharp/bench")  # noqa: S108
CONFIG_ID = "XS"
VARIANTS = ("batch_1", "batch_2", "single_1", "single_2")
RUN_PREFIX = "bench-2026-12-14-"
NOTE = "engine benchmark repeat: batch vs single, see docs/sharpness.md 5.3"


def run_name(variant: str) -> str:
    """Run name of one benchmark variant."""
    return f"{RUN_PREFIX}{variant}"


def plan_variant(bench_dir: Path, analysis_dir: Path, variant: str) -> list[FileMove]:
    """Copies of one variant's position files; `_time.json` and other non-id files are skipped."""
    sources = [
        path
        for path in (bench_dir / f"{CONFIG_ID}_{variant}").glob("*.json")
        if path.stem.isdigit()
    ]
    return plan_moves(sources, analysis_dir / run_name(variant))


def bench_manifest(variant: str, moves: list[FileMove], created: str) -> RunManifest:
    """Manifest listing the imported ids in ascending order."""
    ids = sorted(move.dfrc_id for move in moves)
    return RunManifest(run_name(variant), CONFIG_ID, 0, created, ids, note=NOTE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="copy files and write manifests (default: dry run)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    created = datetime.now(UTC).isoformat(timespec="seconds")
    plans = {v: plan_variant(BENCH_DIR, ANALYSIS_DIR, v) for v in VARIANTS}
    manifests = {v: bench_manifest(v, moves, created) for v, moves in plans.items()}
    for variant, manifest in manifests.items():
        path = manifest_path(RUNS_DIR, manifest.name)
        if path.exists():
            raise FileExistsError(path)
        logger.info("%s: %d positions -> %s", variant, len(manifest.ids), path)
    if not args.apply:
        logger.info("Dry run; pass --apply to copy files and write manifests")
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for variant, moves in plans.items():
        apply_moves(moves, copy=True)
        write_manifest(manifest_path(RUNS_DIR, run_name(variant)), manifests[variant])


if __name__ == "__main__":
    main()
