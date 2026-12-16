from dataclasses import dataclass
from pathlib import Path

import msgspec

from dfrc_analysis.studies.pool import eval_cp

S2_POSITIONS = Path("web/public/data/positions.json")


class S2Columns(msgspec.Struct):
    """Columns of the explorer's slim positions.json that the studies need; sw and sb are sharpness x 100."""

    id: list[int]
    cp: list[int | None]
    mate: list[int | None]
    sw: list[int | None]
    sb: list[int | None]


@dataclass(frozen=True)
class S2Position:
    """Root evaluation (White POV) and sharpness of one position from the S2 analysis."""

    cp: int | None
    mate: int | None
    sw: int | None
    sb: int | None


def load_s2(path: Path = S2_POSITIONS) -> dict[int, S2Position]:
    """S2 root results by DFRC id."""
    columns = msgspec.json.decode(path.read_bytes(), type=S2Columns)
    return {
        id_: S2Position(cp, mate, sw, sb)
        for id_, cp, mate, sw, sb in zip(
            columns.id,
            columns.cp,
            columns.mate,
            columns.sw,
            columns.sb,
            strict=True,
        )
    }


def root_eval(position: S2Position | None) -> int | None:
    """S2 root evaluation in centipawns (mate as +-10000); None if unknown."""
    if position is None or (position.cp is None and position.mate is None):
        return None
    return eval_cp(position.cp, position.mate)
