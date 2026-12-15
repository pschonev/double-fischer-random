import { DEFAULT_PARAMS, MAX_OLD_OFF } from "./scoring";
import type { Params } from "./types";

export type SliderKey =
  | "windowMonths"
  | "tailMonths"
  | "k"
  | "d"
  | "anchor"
  | "maxOld"
  | "minOpen"
  | "openFloor"
  | "closedFloor"
  | "alpha";

export interface SliderSpec {
  key: SliderKey;
  /** Query parameter name. */
  url: string;
  label: string;
  min: number;
  max: number;
  step: number;
}

export const TEAM_URL = "team";

export const SLIDERS: SliderSpec[] = [
  { key: "windowMonths", url: "win", label: "Full-weight window (months)", min: 6, max: 24, step: 1 },
  { key: "tailMonths", url: "tail", label: "Linear tail (months)", min: 0, max: 12, step: 1 },
  { key: "k", url: "k", label: "Slots k", min: 4, max: 8, step: 1 },
  { key: "d", url: "d", label: "Virtual draws d", min: 0, max: 5, step: 0.5 },
  { key: "anchor", url: "r0", label: "Anchor rating R0", min: 2300, max: 2700, step: 10 },
  { key: "maxOld", url: "old", label: `Max slots older than 12 mo (${MAX_OLD_OFF} = off)`, min: 0, max: MAX_OLD_OFF, step: 1 },
  { key: "minOpen", url: "open", label: "Min open slots", min: 0, max: 4, step: 1 },
  { key: "openFloor", url: "of", label: "Open floor", min: 2500, max: 2700, step: 10 },
  { key: "closedFloor", url: "cf", label: "Closed floor", min: 2600, max: 2750, step: 10 },
  { key: "alpha", url: "a", label: "TAR bonus alpha", min: 0, max: 0.3, step: 0.01 },
];

export interface Preset {
  label: string;
  params: Params;
}

export const PRESETS: Preset[] = [
  { label: "Proposed default", params: DEFAULT_PARAMS },
  { label: "Strict cutoff (qualification day)", params: { ...DEFAULT_PARAMS, tailMonths: 0 } },
  {
    label: "Original spec",
    params: {
      ...DEFAULT_PARAMS,
      windowMonths: 24,
      tailMonths: 0,
      k: 6,
      maxOld: 2,
      minOpen: 2,
      openFloor: 2600,
      closedFloor: 2680,
      includeTeam: false,
    },
  },
  {
    label: "No Guardrails (raw Best-6, 24 mo)",
    params: {
      ...DEFAULT_PARAMS,
      windowMonths: 24,
      tailMonths: 0,
      k: 6,
      d: 0,
      minOpen: 0,
      openFloor: 2600,
      closedFloor: 2600,
    },
  },
  { label: "Strict Elite", params: { ...DEFAULT_PARAMS, d: 3, alpha: 0.15, closedFloor: 2700 } },
];

export function sameParams(a: Params, b: Params): boolean {
  return a.includeTeam === b.includeTeam && SLIDERS.every(({ key }) => a[key] === b[key]);
}
