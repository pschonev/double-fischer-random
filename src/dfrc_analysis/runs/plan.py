from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path

from dfrc_analysis.analysis.packing import packed_ids
from dfrc_analysis.positions.positions import N_FRC, chess960_to_dfrc_uid
from dfrc_analysis.runs.layout import dfrc_id_of, read_params

TOTAL_POSITIONS = N_FRC * N_FRC
STANDARD_CHESS960_ID = 518
STANDARD_ID = chess960_to_dfrc_uid(STANDARD_CHESS960_ID, STANDARD_CHESS960_ID)


def stem_ids(paths: Iterable[Path]) -> set[int]:
    """DFRC ids from numeric file stems."""
    return {int(path.stem) for path in paths if path.stem.isdigit()}


def done_ids(results_dir: Path, packed_dir: Path | None = None) -> set[int]:
    """Ids with a result file in one run directory or packed in `packed_dir` under the run's name."""
    ids = stem_ids(results_dir.glob("*.json"))
    if packed_dir is None:
        return ids
    return ids | packed_ids(packed_dir, results_dir.name)


def analysed_ids(analysis_dir: Path, packed_dir: Path | None = None) -> set[int]:
    """Ids with a result in any run directory or packed part, plus flat legacy files (id from their params)."""
    flat = {dfrc_id_of(read_params(path)) for path in analysis_dir.glob("*.json")}
    ids = flat | stem_ids(analysis_dir.glob("*/*.json"))
    if packed_dir is None:
        return ids
    return ids | packed_ids(packed_dir)


def plan_chunks(ids: Sequence[int], size: int) -> list[list[int]]:
    """Consecutive chunks of at most `size` ids."""
    if size < 1:
        raise ValueError("chunk size must be at least 1")
    return [list(ids[i : i + size]) for i in range(0, len(ids), size)]


def chunk_slice(ids: Sequence[int], size: int, chunk: int) -> list[int]:
    """The ids of chunk number `chunk` (0-based); raise ValueError if there is no such chunk."""
    chunks = plan_chunks(ids, size)
    if not 0 <= chunk < len(chunks):
        raise ValueError(f"chunk {chunk} does not exist; there are {len(chunks)}")
    return chunks[chunk]


def pending_ids(ids: Sequence[int], done: AbstractSet[int]) -> list[int]:
    """Ids without a result yet, in processing order."""
    return [i for i in ids if i not in done]
