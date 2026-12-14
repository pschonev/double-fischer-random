"""One-off: rename flat analysis/*.json to the id convention inside analysis/legacy-xs/."""

import argparse
import logging

from dfrc_analysis.runs.layout import ANALYSIS_DIR
from dfrc_analysis.runs.legacy import apply_moves, plan_migration

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="move the files (default: dry run)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    moves = plan_migration(ANALYSIS_DIR)
    if not args.apply:
        for move in moves:
            logger.info("would move %s -> %s", move.source, move.target)
        logger.info("Dry run: %d files would move; pass --apply", len(moves))
        return
    apply_moves(moves, copy=False)
    logger.info("Moved %d files", len(moves))


if __name__ == "__main__":
    main()
