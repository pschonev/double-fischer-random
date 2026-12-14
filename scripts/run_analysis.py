import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import msgspec

from dfrc_analysis.analysis.analyzer import analyse_dfrc_position
from dfrc_analysis.analysis.config import load_configs
from dfrc_analysis.analysis.results import AnalysisData, AnalysisParams
from dfrc_analysis.positions.positions import dfrc_to_chess960_uids
from dfrc_analysis.runs.layout import write_new

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a DFRC position")
    parser.add_argument(
        "dfrc_id",
        type=int,
        help="Starting DFRC ID to analyze (between 0 and 960*960-1)",
    )
    parser.add_argument(
        "-n",
        "--num_positions",
        type=int,
        default=1,
        help="Number of sequential positions to analyze",
    )
    parser.add_argument(
        "--config",
        type=str,
        choices=sorted(load_configs()),
        default="XS",
        help="Analysis configuration to use",
    )
    parser.add_argument(
        "--hash",
        type=int,
        default=4096,
        help="Total hash budget in MB (batch mode splits it across engines)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of threads to use for Stockfish",
    )
    parser.add_argument(
        "--mode",
        choices=["batch", "single"],
        default="batch",
        help="batch: one single-thread engine per thread; single: one engine with all threads",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    available_cpus = os.process_cpu_count() or 1
    threads: int = args.threads or max(1, available_cpus - 2)
    hash_size: int = args.hash or 1024

    # Validate DFRC ID
    max_id = 960 * 960 - 1
    if not 0 <= args.dfrc_id <= max_id:
        parser.error(f"DFRC ID must be between 0 and {max_id}")

    # Validate that the range doesn't exceed max_id
    if args.dfrc_id + args.num_positions - 1 > max_id:
        parser.error(f"The range of positions exceeds the maximum ID of {max_id}")

    analysis_folder = Path("analysis")
    analysis_folder.mkdir(exist_ok=True)

    for i in range(args.num_positions):
        current_dfrc_id = args.dfrc_id + i
        logger.info(
            "Analyzing position %d (%d/%d)",
            current_dfrc_id,
            i + 1,
            args.num_positions,
        )

        white_id, black_id = dfrc_to_chess960_uids(current_dfrc_id)
        params = AnalysisParams(
            white_id=white_id,
            black_id=black_id,
            cfg_id=args.config,
            hash=hash_size,
            threads=threads,
        )

        analysis_tree, meta = analyse_dfrc_position(
            params=params,
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            mode=args.mode,
            verbose=args.verbose,
        )

        output_file = analysis_folder / f"{current_dfrc_id}.json"
        analysis_data = AnalysisData(
            params=params,
            analyzer="test_analyzer",
            analysis_tree=analysis_tree,
            meta=meta,
        )
        write_new(output_file, msgspec.json.encode(analysis_data))

        logger.info("Analysis saved to %s", output_file)


if __name__ == "__main__":
    main()
