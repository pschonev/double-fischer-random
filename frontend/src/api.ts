export type ParamValue = number | boolean | string;
export type Params = Record<string, ParamValue>;
export type ParamKind = "float" | "int" | "bool" | "choice";
export type MetricKind = "score" | "scalar" | "flag";
export type PositionStatus = "root_only" | "pruned" | "full";
export type MetricValue = number | boolean | null;

export interface ParamSpec {
  key: string;
  label: string;
  kind: ParamKind;
  default: ParamValue;
  min: number | null;
  max: number | null;
  step: number | null;
  options: string[] | null;
  help: string | null;
}

export interface MetricInfo {
  key: string;
  label: string;
  kind: MetricKind;
  description: string;
}

export interface VariantInfo {
  name: string;
  label: string;
  description: string;
  params: ParamSpec[];
  metrics: MetricInfo[];
}

export interface PositionSummary {
  key: string;
  white_id: number;
  black_id: number;
  white: string;
  black: string;
  root_cp: number | null;
  root_mate: number | null;
  nodes: number;
  depth: number;
  status: PositionStatus;
  moves_known: boolean;
}

export interface TreeNodeDTO {
  id: number;
  depth: number;
  label: string;
  san: string | null;
  fen: string | null;
  legal_moves: number | null;
  white_to_move: boolean;
  eval_cp: number | null;
  mate: number | null;
  metrics: Record<string, MetricValue>;
  children: TreeNodeDTO[];
}

export interface AnalysisResponse {
  position: PositionSummary;
  variant: string;
  params: Params;
  white: number | null;
  black: number | null;
  total: number | null;
  metrics: MetricInfo[];
  tree: TreeNodeDTO;
}

export type Shape = "linear" | "logistic";

export interface Scaling {
  shape: Shape;
  good: number;
  cap: number;
}

export interface CompareColumnRequest extends Partial<Scaling> {
  variant: string;
  params: Params;
  label?: string;
}

export interface ColumnStats {
  suggested_cap: number | null;
  corr_balance: number | null;
  corr_forgiveness: number | null;
}

export interface CompareColumn {
  label: string;
  variant: string;
  params: Params;
  stats: ColumnStats;
}

export interface CompareValue {
  white: number | null;
  total: number | null;
  black: number | null;
  playability: number | null;
  forgiveness: number | null;
}

export interface CompareRow {
  position: PositionSummary;
  values: (CompareValue | null)[];
  balance: number | null;
}

export interface CompareResponse {
  columns: CompareColumn[];
  rows: CompareRow[];
  correlations: (number | null)[][];
}

export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function errorMessage(response: Response): Promise<string> {
  const fallback = `${response.status} ${response.statusText}`;
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && "error" in body && typeof body.error === "string") {
      return body.error;
    }
    return fallback;
  } catch {
    return fallback;
  }
}

async function request<T>(url: string, init: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as T;
}

function postJson<T>(url: string, body: unknown, signal: AbortSignal): Promise<T> {
  return request<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export function fetchPositions(signal: AbortSignal): Promise<PositionSummary[]> {
  return request<PositionSummary[]>("/api/positions", { signal });
}

export function fetchVariants(signal: AbortSignal): Promise<VariantInfo[]> {
  return request<VariantInfo[]>("/api/variants", { signal });
}

export function fetchAnalysis(
  key: string,
  variant: string,
  params: Params,
  signal: AbortSignal,
): Promise<AnalysisResponse> {
  return postJson<AnalysisResponse>(`/api/positions/${encodeURIComponent(key)}/analysis`, { variant, params }, signal);
}

export interface CompareOptions {
  includeRootOnly?: boolean;
  balanceThreshold?: number;
}

export function fetchCompare(
  columns: CompareColumnRequest[],
  signal: AbortSignal,
  options: CompareOptions = {},
): Promise<CompareResponse> {
  const body = {
    columns,
    include_root_only: options.includeRootOnly,
    balance_threshold: options.balanceThreshold,
  };
  return postJson<CompareResponse>("/api/compare", body, signal);
}

function isNumberKind(spec: ParamSpec): boolean {
  return spec.kind === "float" || spec.kind === "int";
}

function acceptedValue(spec: ParamSpec, value: ParamValue): ParamValue | null {
  if (isNumberKind(spec)) {
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    const lower = Math.max(value, spec.min ?? value);
    return Math.min(lower, spec.max ?? lower);
  }
  if (spec.kind === "bool") return typeof value === "boolean" ? value : null;
  if (typeof value === "string" && (spec.options ?? []).includes(value)) return value;
  return null;
}

export function resolveParams(specs: ParamSpec[], overrides: Params): Params {
  const resolved: Params = {};
  for (const spec of specs) {
    const override = overrides[spec.key];
    const accepted = override === undefined ? null : acceptedValue(spec, override);
    resolved[spec.key] = accepted ?? spec.default;
  }
  return resolved;
}
