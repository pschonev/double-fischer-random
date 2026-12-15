import type { Dataset, Meta, Position, PositionColumns } from "./types";

const MATE_PAWNS = 100;

function evalPawns(cp: number | null, mate: number | null): number | null {
  if (mate !== null) return mate > 0 ? MATE_PAWNS : -MATE_PAWNS;
  return cp === null ? null : cp / 100;
}

export function columnsToRows(c: PositionColumns): Position[] {
  return c.dfrc_id.map((id, i) => ({
    id,
    whiteId: c.white_id[i],
    blackId: c.black_id[i],
    white: c.white[i],
    black: c.black[i],
    symmetry: c.symmetry[i],
    groupId: c.group_id[i],
    opCode: c.op_code[i],
    rootCp: c.root_cp[i],
    rootMate: c.root_mate[i],
    evalPawns: evalPawns(c.root_cp[i], c.root_mate[i]),
    balance: c.balance[i],
    sharpWhite: c.sharp_white[i],
    sharpBlack: c.sharp_black[i],
    sharpTotal: c.sharp_total[i],
    playability: c.playability[i],
    run: c.run[i],
    config: c.config[i],
    engine: c.engine[i],
    analysedAt: c.analysed_at[i],
    nResults: c.n_results[i],
    fen: c.fen[i],
  }));
}

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status} ${response.statusText}`);
  return (await response.json()) as T;
}

export async function loadDataset(): Promise<Dataset> {
  const [columns, meta] = await Promise.all([
    fetchJson<PositionColumns>("./data/positions.json"),
    fetchJson<Meta>("./data/meta.json"),
  ]);
  const rows = columnsToRows(columns);
  return { rows, byId: new Map(rows.map((row) => [row.id, row])), meta };
}
