// TypeScript port of src/dfrc_analysis/positions/positions.py and siblings.py.
// Checked against siblings.fixture.json (written by `poe web-export`) by `npm run test:siblings`.
// Keep this file free of imports and of non-erasable TypeScript syntax: node runs it directly.

export const N_FRC = 960;

export const OPERATION_CODES = ["---", "--B", "-W-", "-WB", "S--", "S-B", "SW-", "SWB"] as const;
export type OperationCode = (typeof OPERATION_CODES)[number];

export const SYMMETRIES = ["mirrored", "flipped", "asymmetric"] as const;
export type Symmetry = (typeof SYMMETRIES)[number];

export interface SiblingGroup {
  groupId: number;
  members: number[]; // distinct ids, sorted
  codes: [OperationCode, number][]; // (code, id) in OPERATION_CODES order
}

const KNIGHT_POSITIONS: readonly (readonly [number, number])[] = [
  [0, 1], [0, 2], [0, 3], [0, 4],
  [1, 2], [1, 3], [1, 4],
  [2, 3], [2, 4],
  [3, 4],
];

const OPERATION_NAMES: Record<OperationCode, string> = {
  "---": "none (group id)",
  "--B": "reverse Black",
  "-W-": "reverse White",
  "-WB": "reverse both",
  "S--": "swap",
  "S-B": "swap, reverse Black",
  "SW-": "swap, reverse White",
  SWB: "flip",
};

export function operationName(code: OperationCode): string {
  return OPERATION_NAMES[code];
}

/** Chess960 index 0..959 to its back-rank setup, lower case (e.g. 518 -> "rnbqkbnr"). */
export function chess960Setup(index: number): string {
  if (!Number.isInteger(index) || index < 0 || index >= N_FRC) {
    throw new RangeError(`chess960 index not 0 <= ${index} < ${N_FRC}`);
  }
  const position: string[] = Array(8).fill("");
  let n = Math.floor(index / 4);
  const bw = index % 4;
  const bb = n % 4;
  n = Math.floor(n / 4);
  const q = n % 6;
  n = Math.floor(n / 6);

  const bwFile = bw * 2 + 1;
  const bbFile = bb * 2;
  position[bwFile] = "b";
  position[bbFile] = "b";

  const freeForQueen = [0, 1, 2, 3, 4, 5, 6, 7].filter((i) => position[i] === "");
  position[freeForQueen[q]] = "q";

  const available = [0, 1, 2, 3, 4, 5, 6, 7].filter((i) => position[i] === "");
  const [n1, n2] = KNIGHT_POSITIONS[n];
  position[available[n1]] = "n";
  position[available[n2]] = "n";

  const remaining = [0, 1, 2, 3, 4, 5, 6, 7].filter((i) => position[i] === "");
  position[remaining[0]] = "r";
  position[remaining[1]] = "k";
  position[remaining[2]] = "r";
  return position.join("");
}

/** Back-rank setup (lower case) to its Chess960 index 0..959. */
export function scharnagl(setup: string): number {
  const chars = [...setup];
  const bishops = chars.flatMap((p, i) => (p === "b" ? [i] : [])).sort((a, b) => a - b);
  let bb: number;
  let bw: number;
  if (bishops[0] % 2 === 0) {
    bb = Math.floor(bishops[0] / 2);
    bw = Math.floor((bishops[1] - 1) / 2);
  } else {
    bw = Math.floor(bishops[0] / 2);
    bb = Math.floor(bishops[1] / 2);
  }
  const queen = chars.indexOf("q");
  const q = [...Array(queen).keys()].filter((i) => !bishops.includes(i)).length;
  const knights = chars.flatMap((p, i) => (p === "n" ? [i] : []));
  const available = [0, 1, 2, 3, 4, 5, 6, 7].filter((i) => !bishops.includes(i) && i !== queen);
  const [k1, k2] = knights.map((pos) => available.indexOf(pos)).sort((a, b) => a - b);
  const n = KNIGHT_POSITIONS.findIndex(([a, b]) => a === k1 && b === k2);
  return ((n * 6 + q) * 4 + bb) * 4 + bw;
}

const REVERSED: readonly number[] = Array.from({ length: N_FRC }, (_, i) =>
  scharnagl([...chess960Setup(i)].reverse().join("")),
);

/** Chess960 index of the setup read right to left. */
export function reversedSetup(index: number): number {
  if (!Number.isInteger(index) || index < 0 || index >= N_FRC) {
    throw new RangeError(`chess960 index not 0 <= ${index} < ${N_FRC}`);
  }
  return REVERSED[index];
}

/** DFRC id to (White's, Black's) Chess960 indices. */
export function dfrcToChess960(uid: number): [number, number] {
  const total = N_FRC * N_FRC;
  if (!Number.isInteger(uid) || uid < 0 || uid >= total) {
    throw new RangeError(`UID must be in the range [0, ${total - 1}]`);
  }
  if (uid < N_FRC) return [uid, uid];
  const offset = uid - N_FRC;
  const white = Math.floor(offset / (N_FRC - 1));
  const remainder = offset % (N_FRC - 1);
  const black = remainder < white ? remainder : remainder + 1;
  return [white, black];
}

/** (White's, Black's) Chess960 indices to the DFRC id. */
export function chess960ToDfrc(white: number, black: number): number {
  if (white === black) return white;
  const rowBase = N_FRC + white * (N_FRC - 1);
  return rowBase + (black < white ? black : black - 1);
}

export function symmetryType(dfrcId: number): Symmetry {
  const [white, black] = dfrcToChess960(dfrcId);
  if (white === black) return "mirrored";
  if (black === reversedSetup(white)) return "flipped";
  return "asymmetric";
}

function applyOperation(white: number, black: number, code: OperationCode): [number, number] {
  let [first, second] = code[0] === "S" ? [black, white] : [white, black];
  if (code[1] === "W") first = reversedSetup(first);
  if (code[2] === "B") second = reversedSetup(second);
  return [first, second];
}

function codedIds(dfrcId: number): [OperationCode, number][] {
  const [white, black] = dfrcToChess960(dfrcId);
  return OPERATION_CODES.map((code): [OperationCode, number] => [
    code,
    chess960ToDfrc(...applyOperation(white, black, code)),
  ]);
}

/** Sibling group of a position; its group id is the smallest member id. */
export function siblingGroupOf(dfrcId: number): SiblingGroup {
  let codes = codedIds(dfrcId);
  const groupId = Math.min(...codes.map(([, id]) => id));
  if (groupId !== dfrcId) codes = codedIds(groupId);
  const members = [...new Set(codes.map(([, id]) => id))].sort((a, b) => a - b);
  return { groupId, members, codes };
}

/**
 * Starting FEN of a position. Both rooks are the outer rooks, so the X-FEN castling field is always KQkq,
 * which is what build_dfrc_board(...).fen() prints in Python.
 */
export function startFen(white: string, black: string): string {
  return `${black}/pppppppp/8/8/8/8/PPPPPPPP/${white.toUpperCase()} w KQkq - 0 1`;
}

/** First code in OPERATION_CODES that reaches this position from its group id. */
export function operationCode(dfrcId: number): OperationCode {
  return operationCodeIn(siblingGroupOf(dfrcId), dfrcId);
}

/** `operationCode` for a group already computed (loading all rows computes each group once). */
export function operationCodeIn(group: SiblingGroup, dfrcId: number): OperationCode {
  const found = group.codes.find(([, id]) => id === dfrcId);
  if (!found) throw new Error(`position ${dfrcId} is not in its own group`);
  return found[0];
}

/** Distinct members with their first operation code, in OPERATION_CODES order. */
export function membersInCodeOrder(group: SiblingGroup): { id: number; code: OperationCode }[] {
  const seen = new Set<number>();
  const result: { id: number; code: OperationCode }[] = [];
  for (const [code, id] of group.codes) {
    if (seen.has(id)) continue;
    seen.add(id);
    result.push({ id, code });
  }
  return result;
}
