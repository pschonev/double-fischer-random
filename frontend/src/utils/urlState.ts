import type { Params, Scaling } from "../api";

export type Tab = "tree" | "compare" | "overview";

export interface UrlState {
  tab: Tab;
  key: string | null;
  variant: string | null;
  params: Params;
  colorBy: string | null;
  oldParams: Params;
  newParams: Params;
  newVariant: string | null;
  oldScaling: Scaling;
  newScaling: Scaling;
  balanceThreshold: number;
  minBalance: number;
  minScore: number;
}

export const DEFAULT_CUTOFF = 0.5;
export const DEFAULT_BALANCE_THRESHOLD = 50;
export const MIN_BALANCE_THRESHOLD = 1;
export const MAX_BALANCE_THRESHOLD = 500;
export const MAX_CAP = 100;
export const DEFAULT_OLD_SCALING: Scaling = { shape: "linear", good: 0, cap: 1 };
export const DEFAULT_NEW_VARIANT = "playable_lines";
const REGRET_VARIANT = "regret";
const REGRET_SCALING: Scaling = { shape: "linear", good: 0, cap: 0.04 };

export function defaultNewScaling(variant: string | null): Scaling {
  return variant === REGRET_VARIANT ? REGRET_SCALING : DEFAULT_OLD_SCALING;
}

const EMPTY_STATE: UrlState = {
  tab: "tree",
  key: null,
  variant: null,
  params: {},
  colorBy: null,
  oldParams: {},
  newParams: {},
  newVariant: null,
  oldScaling: DEFAULT_OLD_SCALING,
  newScaling: defaultNewScaling(null),
  balanceThreshold: DEFAULT_BALANCE_THRESHOLD,
  minBalance: DEFAULT_CUTOFF,
  minScore: DEFAULT_CUTOFF,
};

export function clampUnit(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function asCutoff(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? clampUnit(value) : DEFAULT_CUTOFF;
}

function asString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function asTab(value: unknown): Tab {
  return value === "compare" || value === "overview" ? value : "tree";
}

export function clampThreshold(value: number): number {
  return Math.min(MAX_BALANCE_THRESHOLD, Math.max(MIN_BALANCE_THRESHOLD, Math.round(value)));
}

function asThreshold(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? clampThreshold(value) : DEFAULT_BALANCE_THRESHOLD;
}

export function scalingError(scaling: Scaling): string | null {
  if (scaling.good < 0) return "good must be at least 0";
  if (scaling.cap > MAX_CAP) return `cap must be at most ${MAX_CAP}`;
  if (scaling.cap <= scaling.good) return "cap must be greater than good";
  return null;
}

function asScaling(value: unknown, fallback: Scaling): Scaling {
  if (typeof value !== "object" || value === null) return fallback;
  const record = value as Record<string, unknown>;
  const { good, cap, shape } = record;
  if (typeof good !== "number" || typeof cap !== "number") return fallback;
  if (shape !== "linear" && shape !== "logistic") return fallback;
  const scaling: Scaling = { shape, good, cap };
  return Number.isFinite(good) && Number.isFinite(cap) && scalingError(scaling) === null ? scaling : fallback;
}

function asParams(value: unknown): Params {
  const params: Params = {};
  if (typeof value !== "object" || value === null) return params;
  for (const [name, item] of Object.entries(value)) {
    const entry: unknown = item;
    if (typeof entry === "number" || typeof entry === "boolean" || typeof entry === "string") {
      params[name] = entry;
    }
  }
  return params;
}

export function readUrlState(): UrlState {
  try {
    const raw = window.location.hash.slice(1);
    if (raw === "") return EMPTY_STATE;
    const data: unknown = JSON.parse(decodeURIComponent(raw));
    if (typeof data !== "object" || data === null) return EMPTY_STATE;
    const record = data as Record<string, unknown>;
    const newVariant = asString(record.newVariant) ?? (record.newScaling === undefined ? null : REGRET_VARIANT);
    return {
      tab: asTab(record.tab),
      key: asString(record.key),
      variant: asString(record.variant),
      params: asParams(record.params),
      colorBy: asString(record.colorBy),
      oldParams: asParams(record.oldParams),
      newParams: asParams(record.newParams),
      oldScaling: asScaling(record.oldScaling, DEFAULT_OLD_SCALING),
      newVariant,
      newScaling: asScaling(record.newScaling, defaultNewScaling(newVariant)),
      balanceThreshold: asThreshold(record.balanceThreshold),
      minBalance: asCutoff(record.minBalance),
      minScore: asCutoff(record.minScore),
    };
  } catch {
    return EMPTY_STATE;
  }
}

export function writeUrlState(state: UrlState): void {
  try {
    window.history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(state))}`);
  } catch {
    return;
  }
}
