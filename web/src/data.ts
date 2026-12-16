import { rowScores, SHARP_SCALE } from "./scores";
import { dfrcToChess960, operationCodeIn, siblingGroupOf, symmetryType } from "./siblings";
import type { Dataset, Meta, Position, PositionColumns } from "./types";

const MATE_PAWNS = 100;

function evalPawns(cp: number | null, mate: number | null): number | null {
  if (mate !== null) return mate > 0 ? MATE_PAWNS : -MATE_PAWNS;
  return cp === null ? null : cp / 100;
}

function hundredths(value: number | null): number | null {
  return value === null ? null : value / SHARP_SCALE;
}

/** Stored columns to rows; everything derivable from the id, the run table and the score definition is computed here. */
export function columnsToRows(c: PositionColumns, meta: Meta): Position[] {
  return c.id.map((id, i) => {
    const [whiteId, blackId] = dfrcToChess960(id);
    const group = siblingGroupOf(id);
    const scores = rowScores(c.cp[i], c.mate[i], c.sw[i], c.sb[i], meta.score);
    return {
      id,
      whiteId,
      blackId,
      symmetry: symmetryType(id),
      groupId: group.groupId,
      opCode: operationCodeIn(group, id),
      rootCp: c.cp[i],
      rootMate: c.mate[i],
      evalPawns: evalPawns(c.cp[i], c.mate[i]),
      balance: scores.balance,
      sharpWhite: hundredths(c.sw[i]),
      sharpBlack: hundredths(c.sb[i]),
      sharpTotal: scores.sharpTotal,
      playability: scores.playability,
      run: meta.runs[c.run[i]],
    };
  });
}

function toDataset(columns: PositionColumns, meta: Meta, complete: boolean): Dataset {
  const rows = columnsToRows(columns, meta);
  return { rows, byId: new Map(rows.map((row) => [row.id, row])), meta, complete };
}

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status} ${response.statusText}`);
  return (await response.json()) as T;
}

/** meta.json and first-page.json (the first rows of the default sort): small, shown immediately. */
export async function loadFirstPage(): Promise<Dataset> {
  const [columns, meta] = await Promise.all([
    fetchJson<PositionColumns>("./data/first-page.json"),
    fetchJson<Meta>("./data/meta.json"),
  ]);
  return toDataset(columns, meta, false);
}

/** positions.json: the full table, fetched after the first page is on screen. */
export async function loadFullTable(meta: Meta): Promise<Dataset> {
  return toDataset(await fetchJson<PositionColumns>("./data/positions.json"), meta, true);
}
