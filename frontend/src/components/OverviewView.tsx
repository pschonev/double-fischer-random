import { useEffect, useMemo, useState } from "react";
import { fetchCompare, messageOf, resolveParams } from "../api";
import type {
  ColumnStats,
  CompareColumnRequest,
  CompareResponse,
  CompareRow,
  CompareValue,
  ParamValue,
  Params,
  Scaling,
  VariantInfo,
} from "../api";
import { formatEval } from "../utils/format";
import {
  DEFAULT_NEW_VARIANT,
  MAX_BALANCE_THRESHOLD,
  MIN_BALANCE_THRESHOLD,
  clampThreshold,
  scalingError,
} from "../utils/urlState";
import Histogram from "./Histogram";
import OverviewCutoffs, { STANDARD_LABEL, isStandard } from "./OverviewCutoffs";
import OverviewScatter from "./OverviewScatter";
import type { ScatterPoint } from "./OverviewScatter";
import OverviewTable from "./OverviewTable";
import PlayabilityScaling from "./PlayabilityScaling";
import { ParamControl } from "./VariantPanel";

interface Props {
  variants: VariantInfo[] | null;
  variantsError: string | null;
  oldParams: Params;
  newParams: Params;
  newVariant: string | null;
  oldScaling: Scaling;
  newScaling: Scaling;
  balanceThreshold: number;
  minBalance: number;
  minScore: number;
  onMinBalance: (value: number) => void;
  onMinScore: (value: number) => void;
  onOldParams: (params: Params) => void;
  onNewParams: (params: Params) => void;
  onNewVariant: (name: string) => void;
  onOldScaling: (scaling: Scaling) => void;
  onNewScaling: (scaling: Scaling) => void;
  onBalanceThreshold: (value: number) => void;
  onOpen: (key: string, variant: string) => void;
}

interface SettingsProps {
  idPrefix: string;
  title: string;
  info: VariantInfo | null;
  params: Params | null;
  scaling: Scaling;
  stats: ColumnStats | null;
  choices?: VariantInfo[];
  onVariant?: (name: string) => void;
  onParams: (params: Params) => void;
  onScaling: (scaling: Scaling) => void;
}

type View = "table" | "distributions";
type Measure = "total" | "playability" | "balance";

interface ScatterOption {
  id: Measure;
  label: string;
  xLabel: string;
  yLabel: string;
}

const OLD_VARIANT = "count_v1";
const OLD_LABEL = `Old (${OLD_VARIANT})`;
const DEBOUNCE_MS = 250;
const MIN_BINS = 5;
const MAX_BINS = 40;
const DEFAULT_BINS = 15;
const VIEWS: readonly { id: View; label: string }[] = [
  { id: "table", label: "Table" },
  { id: "distributions", label: "Distributions" },
];

function scatterOptions(newLabel: string): ScatterOption[] {
  return [
    { id: "total", label: "Sharpness", xLabel: "Old sharpness", yLabel: `${newLabel} sharpness` },
    { id: "playability", label: "Playability", xLabel: "Old playability", yLabel: `${newLabel} playability` },
    {
      id: "balance",
      label: `Balance vs sharp score (${newLabel})`,
      xLabel: "Balance",
      yLabel: `${newLabel} sharp score`,
    },
  ];
}

function fixed(value: number): string {
  return value.toFixed(3);
}

function pawns(value: number): string {
  return formatEval(Math.round(value), null);
}

function valuesOf(rows: CompareRow[], column: number, measure: keyof CompareValue): (number | null)[] {
  return rows.map((r) => r.values[column]?.[measure] ?? null);
}

function pointOf(row: CompareRow, measure: Measure): [number | null, number | null] {
  if (measure === "balance") return [row.balance, row.values[1]?.forgiveness ?? null];
  return [row.values[0]?.[measure] ?? null, row.values[1]?.[measure] ?? null];
}

function ColumnSettings({
  idPrefix,
  title,
  info,
  params,
  scaling,
  stats,
  choices,
  onVariant,
  onParams,
  onScaling,
}: SettingsProps) {
  return (
    <details open className="rounded border border-line p-2">
      <summary className="cursor-pointer font-semibold">{title}: Settings</summary>
      {choices !== undefined && onVariant !== undefined && info !== null && (
        <div className="mt-2">
          <label htmlFor={`${idPrefix}-variant`} className="mb-0.5 block">
            Variant
          </label>
          <select
            id={`${idPrefix}-variant`}
            className="field w-full"
            value={info.name}
            onChange={(e) => onVariant(e.target.value)}
          >
            {choices.map((v) => (
              <option key={v.name} value={v.name}>
                {v.label}
              </option>
            ))}
          </select>
          <p className="mt-1 text-xs text-muted">{info.description}</p>
        </div>
      )}
      {info === null || params === null ? (
        <p className="mt-2 text-muted">Variant unavailable.</p>
      ) : (
        <div className="mt-2 space-y-3">
          {info.params.map((spec) => (
            <ParamControl
              key={spec.key}
              spec={spec}
              idPrefix={`${idPrefix}-param`}
              value={params[spec.key] ?? spec.default}
              onChange={(value: ParamValue) => onParams({ ...params, [spec.key]: value })}
            />
          ))}
          <button type="button" className="btn" onClick={() => onParams({})}>
            Reset to defaults
          </button>
        </div>
      )}
      <div className="mt-3">
        <PlayabilityScaling idPrefix={idPrefix} scaling={scaling} stats={stats} onScaling={onScaling} />
      </div>
    </details>
  );
}

export default function OverviewView({
  variants,
  variantsError,
  oldParams,
  newParams,
  newVariant,
  oldScaling,
  newScaling,
  balanceThreshold,
  minBalance,
  minScore,
  onMinBalance,
  onMinScore,
  onOldParams,
  onNewParams,
  onNewVariant,
  onOldScaling,
  onNewScaling,
  onBalanceThreshold,
  onOpen,
}: Props) {
  const [response, setResponse] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("table");
  const [measure, setMeasure] = useState<Measure>("total");
  const [bins, setBins] = useState(DEFAULT_BINS);
  const [hoverKey, setHoverKey] = useState<string | null>(null);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);

  const oldInfo = useMemo(() => variants?.find((v) => v.name === OLD_VARIANT) ?? null, [variants]);
  const newChoices = useMemo(() => (variants ?? []).filter((v) => v.name !== OLD_VARIANT), [variants]);
  const newInfo = useMemo(
    () =>
      newChoices.find((v) => v.name === newVariant) ??
      newChoices.find((v) => v.name === DEFAULT_NEW_VARIANT) ??
      newChoices[0] ??
      null,
    [newChoices, newVariant],
  );
  const newName = newInfo?.name ?? null;
  const newLabel = `New (${newInfo?.label ?? "variant"})`;
  const oldResolved = useMemo(
    () => (oldInfo === null ? null : resolveParams(oldInfo.params, oldParams)),
    [oldInfo, oldParams],
  );
  const newResolved = useMemo(
    () => (newInfo === null ? null : resolveParams(newInfo.params, newParams)),
    [newInfo, newParams],
  );
  const invalidScaling = scalingError(oldScaling) ?? scalingError(newScaling);

  useEffect(() => {
    if (oldResolved === null || newResolved === null || newName === null || invalidScaling !== null) return;
    const columns: CompareColumnRequest[] = [
      { variant: OLD_VARIANT, params: oldResolved, label: OLD_LABEL, ...oldScaling },
      { variant: newName, params: newResolved, label: newLabel, ...newScaling },
    ];
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    const timer = setTimeout(() => {
      fetchCompare(columns, controller.signal, { includeRootOnly: true, balanceThreshold })
        .then((result) => {
          if (controller.signal.aborted) return;
          setResponse(result);
          setLoading(false);
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted) return;
          setError(messageOf(e));
          setLoading(false);
        });
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [oldResolved, newResolved, newName, newLabel, oldScaling, newScaling, invalidScaling, balanceThreshold]);

  const rows = useMemo(() => response?.rows ?? [], [response]);
  const spearman = response?.correlations[0]?.[1] ?? null;

  const standardIndex = useMemo(() => rows.findIndex(isStandard), [rows]);
  const standard = rows[standardIndex] ?? null;
  const standardKey = standard?.position.key ?? null;

  const options = useMemo(() => scatterOptions(newLabel), [newLabel]);
  const option = options.find((o) => o.id === measure) ?? options[0];
  const points = useMemo(
    () =>
      rows.flatMap((r): ScatterPoint[] => {
        const [x, y] = pointOf(r, measure);
        if (r.position.status === "root_only" || x === null || y === null) return [];
        return [{ key: r.position.key, x, y }];
      }),
    [rows, measure],
  );

  const distributions = useMemo(
    () =>
      [
        { title: "Root eval (pawns)", values: rows.map((r) => r.position.root_cp), format: pawns },
        { title: "Balance", values: rows.map((r) => r.balance), format: fixed },
        { title: "Old sharpness (raw)", values: valuesOf(rows, 0, "total"), format: fixed },
        { title: `${newLabel} sharpness (raw)`, values: valuesOf(rows, 1, "total"), format: fixed },
        { title: "Old sharp score", values: valuesOf(rows, 0, "forgiveness"), format: fixed },
        { title: `${newLabel} sharp score`, values: valuesOf(rows, 1, "forgiveness"), format: fixed },
        { title: "Old playability", values: valuesOf(rows, 0, "playability"), format: fixed },
        { title: `${newLabel} playability`, values: valuesOf(rows, 1, "playability"), format: fixed },
      ].map((d) => ({ ...d, marker: d.values[standardIndex] ?? null })),
    [rows, newLabel, standardIndex],
  );

  return (
    <div className="grid h-full grid-cols-[minmax(0,1fr)_26rem]">
      <div className="flex min-h-0 min-w-0 flex-col gap-2 p-3">
        <div className="flex flex-wrap items-center gap-3">
          <div role="group" aria-label="Overview view" className="flex gap-1">
            {VIEWS.map((v) => (
              <button
                key={v.id}
                type="button"
                aria-pressed={view === v.id}
                className={`btn ${view === v.id ? "bg-soft font-semibold" : ""}`}
                onClick={() => setView(v.id)}
              >
                {v.label}
              </button>
            ))}
          </div>
          {view === "table" ? (
            <span className="text-muted">
              Click a row to open it in the Tree tab with the selected New variant. Click a scatter dot to locate its row.
            </span>
          ) : (
            <label className="flex items-center gap-2">
              Bins
              <input
                type="range"
                className="accent-accent"
                min={MIN_BINS}
                max={MAX_BINS}
                value={bins}
                onChange={(e) => setBins(Number(e.target.value))}
              />
              <span className="font-mono tabular-nums">{bins}</span>
            </label>
          )}
          {error !== null && (
            <span role="alert" className="text-danger">
              {error}
            </span>
          )}
          {invalidScaling !== null && (
            <span role="alert" className="text-danger">
              Playability scaling: {invalidScaling}
            </span>
          )}
          {variantsError !== null && (
            <span role="alert" className="text-danger">
              {variantsError}
            </span>
          )}
        </div>
        <div className="min-h-0 flex-1">
          {view === "table" ? (
            <OverviewTable
              rows={rows}
              spearman={spearman}
              loading={loading}
              balanceThreshold={balanceThreshold}
              hoverKey={hoverKey}
              selectedKey={selectedKey}
              onHover={setHoverKey}
              onOpen={(key) => {
                if (newName !== null) onOpen(key, newName);
              }}
              oldLabel={OLD_LABEL}
              newLabel={newLabel}
              minBalance={minBalance}
              minScore={minScore}
              standardKey={standardKey}
            />
          ) : (
            <div className={`h-full overflow-auto ${loading ? "opacity-60" : ""}`}>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(18rem,1fr))] gap-3">
                {distributions.map((d) => (
                  <Histogram
                    key={d.title}
                    title={d.title}
                    values={d.values}
                    bins={bins}
                    format={d.format}
                    marker={d.marker}
                    markerLabel={STANDARD_LABEL}
                  />
                ))}
              </div>
              <p className="mt-2 text-xs text-muted">
                All {rows.length} positions, including root-only ones. Root-only positions have no sharpness or sharp
                score and a playability of 0.
              </p>
            </div>
          )}
        </div>
      </div>

      <aside className="space-y-3 overflow-y-auto border-l border-line bg-panel p-3">
        <ColumnSettings
          idPrefix="old"
          title={OLD_LABEL}
          info={oldInfo}
          params={oldResolved}
          scaling={oldScaling}
          stats={response?.columns[0]?.stats ?? null}
          onParams={onOldParams}
          onScaling={onOldScaling}
        />
        <ColumnSettings
          idPrefix="new"
          title={newLabel}
          info={newInfo}
          params={newResolved}
          scaling={newScaling}
          stats={response?.columns[1]?.stats ?? null}
          choices={newChoices}
          onVariant={onNewVariant}
          onParams={onNewParams}
          onScaling={onNewScaling}
        />
        <OverviewCutoffs
          minBalance={minBalance}
          minScore={minScore}
          standard={standard}
          onMinBalance={onMinBalance}
          onMinScore={onMinScore}
        />
        <div>
          <label htmlFor="balance-threshold" className="mb-0.5 block">
            Balance threshold (cp)
          </label>
          <input
            id="balance-threshold"
            type="number"
            className="field w-24"
            min={MIN_BALANCE_THRESHOLD}
            max={MAX_BALANCE_THRESHOLD}
            value={balanceThreshold}
            onChange={(e) => {
              if (e.target.value === "" || Number.isNaN(Number(e.target.value))) return;
              onBalanceThreshold(clampThreshold(Number(e.target.value)));
            }}
          />
          <p className="mt-1 text-xs text-muted">
            The cp at which balance reaches 0. Balance is a ramp from 1 at 0 cp down to 0 at the threshold, with its
            midpoint at threshold/2.
          </p>
        </div>
        <section aria-label="Scatter plot" className="space-y-2">
          <div className="flex items-center gap-2">
            <label htmlFor="scatter-measure">Scatter</label>
            <select
              id="scatter-measure"
              className="field"
              value={measure}
              onChange={(e) => setMeasure(options.find((o) => o.id === e.target.value)?.id ?? "total")}
            >
              {options.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          <OverviewScatter
            points={points}
            xLabel={option?.xLabel ?? ""}
            yLabel={option?.yLabel ?? ""}
            hoverKey={hoverKey}
            selectedKey={selectedKey}
            standardKey={standardKey}
            standardLabel={STANDARD_LABEL}
            onHover={setHoverKey}
            onSelect={setSelectedKey}
          />
        </section>
      </aside>
    </div>
  );
}
