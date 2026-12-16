// TypeScript port of the score formulas in src/dfrc_analysis/sharpness/playability.py and variants.py
// (quadratic_balance, combine_colours, forgiveness, playability), driven by the score definition in meta.json.
// Checked against scores.fixture.json (written by `poe web-export`) by `npm run test:scores`.
// Keep this file free of runtime imports and of non-erasable TypeScript syntax: node runs it directly.
import type { ScoreDefinition } from "./types";

/** Sharpness is stored as whole hundredths (sw, sb in positions.json). */
export const SHARP_SCALE = 100;

const LOGISTIC_HALF_RANGE = 5;

export interface RowScores {
  balance: number | null;
  sharpTotal: number | null;
  playability: number | null;
}

function sigma(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function ramp(x: number, good: number, cap: number, shape: string): number {
  const t = Math.min(Math.max((x - good) / (cap - good), 0), 1);
  if (shape === "linear") return 1 - t;
  if (shape !== "logistic") throw new Error(`unknown forgiveness shape: ${shape}`);
  const low = sigma(-LOGISTIC_HALF_RANGE);
  const high = sigma(LOGISTIC_HALF_RANGE);
  const steep = sigma(2 * LOGISTIC_HALF_RANGE * (t - 0.5));
  return 1 - (steep - low) / (high - low);
}

/** Harmonic mean (generalized mean with p = -1); 0 if either value is 0. */
function harmonicMean(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return ((a ** -1 + b ** -1) / 2) ** -1;
}

function combineColours(white: number | null, black: number | null, how: string): number | null {
  if (white === null || black === null) return null;
  if (how === "worst") return Math.max(white, black);
  if (how === "mean") return (white + black) / 2;
  if (how === "harmonic") return 1 - harmonicMean(1 - Math.min(white, 1), 1 - Math.min(black, 1));
  throw new Error(`unknown combine mode: ${how}`);
}

/** Balance, total sharpness and playability from the stored root eval and the sharpness hundredths `sw`, `sb`. */
export function rowScores(
  cp: number | null,
  mate: number | null,
  sw: number | null,
  sb: number | null,
  score: ScoreDefinition,
): RowScores {
  let balance: number | null = null;
  if (mate !== null) balance = 0;
  else if (cp !== null) balance = Math.max(0, 1 - (cp / score.balance_zero_at) ** 2);

  const white = sw === null ? null : sw / SHARP_SCALE;
  const black = sb === null ? null : sb / SHARP_SCALE;
  const sharpTotal = combineColours(white, black, String(score.params.combine));

  if (balance === null) return { balance, sharpTotal, playability: null };
  if (sharpTotal === null) return { balance, sharpTotal, playability: 0 };
  const forgiving = ramp(sharpTotal, score.forgiveness_good, score.forgiveness_cap, score.forgiveness_shape);
  return { balance, sharpTotal, playability: harmonicMean(balance, forgiving) };
}
