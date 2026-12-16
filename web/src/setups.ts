import { chess960Setup, N_FRC, startFen } from "./siblings";

const SETUPS: (string | undefined)[] = Array(N_FRC).fill(undefined);

/** Back-rank setup of a Chess960 index, computed on first use (rows store only the indices). */
export function setupOf(index: number): string {
  const known = SETUPS[index];
  if (known !== undefined) return known;
  const setup = chess960Setup(index);
  SETUPS[index] = setup;
  return setup;
}

export function fenOfIds(whiteId: number, blackId: number): string {
  return startFen(setupOf(whiteId), setupOf(blackId));
}
