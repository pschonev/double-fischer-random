from datetime import UTC, datetime
from pathlib import Path

import msgspec

from dfrc_analysis.analysis.results import AnalysisParams
from dfrc_analysis.positions.positions import chess960_to_dfrc_uid

ANALYSIS_DIR = Path("analysis")
RESULTS_DIR = Path("results")
RUNS_DIR = Path("runs")


def utc_now() -> str:
    """Current UTC time, ISO 8601 to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class ParamsHeader(msgspec.Struct):
    """Only the params of an analysis file; the tree is skipped while decoding."""

    params: AnalysisParams


def dfrc_id_of(params: AnalysisParams) -> int:
    """DFRC id of an analysis: the single source of truth for result file names."""
    return chess960_to_dfrc_uid(params.white_id, params.black_id)


def read_params(path: Path) -> AnalysisParams:
    """Read the params of one analysis file."""
    return msgspec.json.decode(path.read_bytes(), type=ParamsHeader).params


def result_path(results_dir: Path, dfrc_id: int) -> Path:
    """Result file of one position inside a run directory."""
    return results_dir / f"{dfrc_id}.json"


def write_new(path: Path, payload: bytes) -> None:
    """Write `path` via a temporary file; raise FileExistsError instead of overwriting."""
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(payload)
    tmp.rename(path)
