import { useEffect, useMemo, useRef, useState } from "react";
import type { CompareRow, CompareValue, PositionSummary } from "../api";
import { formatEval, formatNumber, rootSortValue } from "../utils/format";
import { STATUS_LABELS } from "./PositionList";

interface Props {
  rows: CompareRow[];
  spearman: number | null;
  loading: boolean;
  balanceThreshold: number;
  hoverKey: string | null;
  selectedKey: string | null;
  onHover: (key: string | null) => void;
  onOpen: (key: string) => void;
  oldLabel: string;
  newLabel: string;
  minBalance: number;
  minScore: number;
  standardKey: string | null;
}

type NumericKey = "balance" | "oldTotal" | "oldScore" | "oldPlay" | "newTotal" | "newScore" | "newPlay";
type SortKey = "key" | "white" | "black" | "status" | "pass" | "root" | NumericKey;
type PassFilter = "all" | "pass" | "fail";

interface Header {
  key: SortKey;
  label: string;
  title?: string;
  side?: "old" | "new";
}

interface NumericColumn extends Header {
  key: NumericKey;
  value: (row: CompareRow) => number | null;
  fixedMax: number | null;
}

function valueOf(column: number, measure: keyof CompareValue): (row: CompareRow) => number | null {
  return (row) => row.values[column]?.[measure] ?? null;
}

const NUMERIC_COLUMNS: readonly NumericColumn[] = [
  { key: "balance", label: "Balance", title: "Root balance score", value: (r) => r.balance, fixedMax: 1 },
  { key: "oldTotal", label: "Old sharp", side: "old", title: "raw sharpness", value: valueOf(0, "total"), fixedMax: null },
  {
    key: "oldScore",
    label: "Old score",
    side: "old",
    title: "sharp score (rescaled, 1 = forgiving)",
    value: valueOf(0, "forgiveness"),
    fixedMax: 1,
  },
  { key: "oldPlay", label: "Old play", side: "old", title: "playability", value: valueOf(0, "playability"), fixedMax: 1 },
  { key: "newTotal", label: "New sharp", side: "new", title: "raw sharpness", value: valueOf(1, "total"), fixedMax: null },
  {
    key: "newScore",
    label: "New score",
    side: "new",
    title: "sharp score (rescaled, 1 = forgiving)",
    value: valueOf(1, "forgiveness"),
    fixedMax: 1,
  },
  { key: "newPlay", label: "New play", side: "new", title: "playability", value: valueOf(1, "playability"), fixedMax: 1 },
];

const HEADERS: readonly Header[] = [
  { key: "key", label: "Key" },
  { key: "white", label: "White" },
  { key: "black", label: "Black" },
  { key: "status", label: "Status" },
  { key: "pass", label: "Pass", title: "Has sharpness, balance and New sharp score at or above the cutoffs" },
  { key: "root", label: "Root eval" },
  ...NUMERIC_COLUMNS,
];
const EVAL_CLIP_CP = 150;
const BAR_DIGITS = 4;

function headerTitle(header: Header, oldLabel: string, newLabel: string): string | undefined {
  if (header.side === undefined) return header.title;
  return `${header.side === "old" ? oldLabel : newLabel} ${header.title}`;
}

function numericValue(row: CompareRow, column: NumericColumn): number | null {
  return column.value(row);
}

function sortValue(row: CompareRow, key: SortKey): string | number | null {
  const numeric = NUMERIC_COLUMNS.find((c) => c.key === key);
  if (numeric !== undefined) return numericValue(row, numeric);
  switch (key) {
    case "key":
      return row.position.key;
    case "white":
      return row.position.white;
    case "black":
      return row.position.black;
    case "status":
      return row.position.status;
    default:
      return rootSortValue(row.position);
  }
}

function compareValues(a: string | number, b: string | number): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b), undefined, { numeric: true });
}

function passes(row: CompareRow, minBalance: number, minScore: number): boolean {
  const own = row.values[1];
  if (own === undefined || own === null || own.total === null || own.forgiveness === null) return false;
  return row.balance !== null && row.balance >= minBalance && own.forgiveness >= minScore;
}

function sortRows(
  rows: CompareRow[],
  getValue: (row: CompareRow) => string | number | null,
  descending: boolean,
): CompareRow[] {
  const direction = descending ? -1 : 1;
  return [...rows].sort((a, b) => {
    const va = getValue(a);
    const vb = getValue(b);
    if (va === null && vb === null) return 0;
    if (va === null) return 1;
    if (vb === null) return -1;
    return compareValues(va, vb) * direction;
  });
}

function matches(position: PositionSummary, text: string): boolean {
  const needle = text.trim().toLowerCase();
  if (needle === "") return true;
  return [position.key, position.white, position.black].some((s) => s.toLowerCase().includes(needle));
}

function EvalBar({ position }: { position: PositionSummary }) {
  const value = rootSortValue(position);
  if (value === null) return null;
  const clipped = Math.max(-EVAL_CLIP_CP, Math.min(EVAL_CLIP_CP, value));
  const half = (Math.abs(clipped) / EVAL_CLIP_CP) * 50;
  return (
    <span aria-hidden className="relative ml-2 inline-block h-2 w-20 bg-soft align-middle">
      <span
        className={`absolute inset-y-0 ${clipped >= 0 ? "bg-accent" : "bg-muted"}`}
        style={{ left: clipped >= 0 ? "50%" : `${50 - half}%`, width: `${half}%` }}
      />
      <span className="absolute inset-y-0 left-1/2 w-px bg-fg" />
    </span>
  );
}

function BarCell({ value, max }: { value: number | null; max: number }) {
  const width = value === null || max <= 0 ? 0 : Math.min(100, Math.max(0, (value / max) * 100));
  return (
    <td className="cell relative min-w-20 py-0 text-right font-mono tabular-nums">
      <span aria-hidden className="absolute inset-y-0.5 left-0 bg-accent/30" style={{ width: `${width}%` }} />
      <span className="relative">{formatNumber(value, BAR_DIGITS)}</span>
    </td>
  );
}

export default function OverviewTable({
  rows,
  spearman,
  loading,
  balanceThreshold,
  hoverKey,
  selectedKey,
  onHover,
  onOpen,
  oldLabel,
  newLabel,
  minBalance,
  minScore,
  standardKey,
}: Props) {
  const [text, setText] = useState("");
  const [hideRootOnly, setHideRootOnly] = useState(true);
  const [passFilter, setPassFilter] = useState<PassFilter>("all");
  const [sortBy, setSortBy] = useState<SortKey>("key");
  const [descending, setDescending] = useState(false);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  const listed = useMemo(
    () => rows.filter((r) => (!hideRootOnly || r.position.status !== "root_only") && matches(r.position, text)),
    [rows, hideRootOnly, text],
  );
  const passCount = useMemo(
    () => listed.filter((r) => passes(r, minBalance, minScore)).length,
    [listed, minBalance, minScore],
  );
  const visible = useMemo(() => {
    const kept = listed.filter((r) => passFilter === "all" || passes(r, minBalance, minScore) === (passFilter === "pass"));
    const getValue = (row: CompareRow) =>
      sortBy === "pass" ? Number(passes(row, minBalance, minScore)) : sortValue(row, sortBy);
    return sortRows(kept, getValue, descending);
  }, [listed, passFilter, minBalance, minScore, sortBy, descending]);

  const maxes = useMemo(
    () =>
      NUMERIC_COLUMNS.map(
        (c) => c.fixedMax ?? Math.max(0, ...visible.map((r) => numericValue(r, c) ?? 0)),
      ),
    [visible],
  );
  const withBothTotals = visible.filter((r) => r.values.every((v) => (v?.total ?? null) !== null)).length;

  useEffect(() => {
    if (selectedKey !== null) rowRefs.current.get(selectedKey)?.scrollIntoView({ block: "nearest" });
  }, [selectedKey]);

  const toggleSort = (key: SortKey) => {
    if (sortBy === key) {
      setDescending(!descending);
      return;
    }
    setSortBy(key);
    setDescending(false);
  };

  const ariaSort = (key: SortKey) => {
    if (sortBy !== key) return "none";
    return descending ? "descending" : "ascending";
  };

  return (
    <section aria-label="Overview table" className="flex h-full min-h-0 flex-col rounded border border-line bg-panel">
      <div className="flex flex-wrap items-center gap-3 border-b border-line p-2">
        <label htmlFor="overview-filter">Filter</label>
        <input
          id="overview-filter"
          type="search"
          className="field w-48"
          placeholder="key or back rank"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <label className="flex items-center gap-1">
          <input type="checkbox" checked={hideRootOnly} onChange={(e) => setHideRootOnly(e.target.checked)} />
          hide root-only
        </label>
        <label htmlFor="overview-pass-filter">Show</label>
        <select
          id="overview-pass-filter"
          className="field"
          value={passFilter}
          onChange={(e) => setPassFilter(e.target.value === "pass" ? "pass" : e.target.value === "fail" ? "fail" : "all")}
        >
          <option value="all">All</option>
          <option value="pass">Pass</option>
          <option value="fail">Fail</option>
        </select>
        {loading && <span className="text-muted">Updating…</span>}
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <table className="w-full text-xs">
          <thead className="sticky top-0 z-10 bg-panel">
            <tr>
              {HEADERS.map((h) => (
                <th key={h.key} className="cell border-b border-line" aria-sort={ariaSort(h.key)} title={headerTitle(h, oldLabel, newLabel)}>
                  <button type="button" onClick={() => toggleSort(h.key)}>
                    {h.label}
                    {sortBy === h.key ? (descending ? " ▼" : " ▲") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map((row) => {
              const p = row.position;
              const active = p.key === hoverKey || p.key === selectedKey;
              return (
                <tr
                  key={p.key}
                  ref={(el) => {
                    if (el === null) rowRefs.current.delete(p.key);
                    else rowRefs.current.set(p.key, el);
                  }}
                  tabIndex={0}
                  className={`scroll-mt-8 cursor-pointer border-t border-line hover:bg-soft ${
                    active ? "bg-soft font-semibold" : ""
                  }`}
                  onClick={() => onOpen(p.key)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") onOpen(p.key);
                  }}
                  onMouseEnter={() => onHover(p.key)}
                  onMouseLeave={() => onHover(null)}
                >
                  <td className="cell py-0 font-mono">
                    {p.key}
                    {p.key === standardKey && <span className="badge ml-1">standard</span>}
                  </td>
                  <td className="cell py-0 font-mono uppercase">{p.white}</td>
                  <td className="cell py-0 font-mono uppercase">{p.black}</td>
                  <td className="cell py-0">
                    <span className="badge">{STATUS_LABELS[p.status]}</span>
                    {!p.moves_known && <span className="badge ml-1">legacy</span>}
                  </td>
                  <td className="cell py-0 text-center">{passes(row, minBalance, minScore) ? "✓" : "–"}</td>
                  <td className="cell py-0 font-mono tabular-nums">
                    {formatEval(p.root_cp, p.root_mate)}
                    <EvalBar position={p} />
                  </td>
                  {NUMERIC_COLUMNS.map((c, i) => (
                    <BarCell key={c.key} value={numericValue(row, c)} max={maxes[i] ?? 0} />
                  ))}
                </tr>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td className="cell text-muted" colSpan={HEADERS.length}>
                  No matching positions.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="border-t border-line p-2 text-xs text-muted">
        {passCount} of {listed.length} pass. {visible.length} rows shown, {withBothTotals} with sharpness. Spearman of Old vs New total (all positions):{" "}
        <span className="font-mono">{formatNumber(spearman, 3)}</span>. Balance threshold: {balanceThreshold} cp.
      </p>
    </section>
  );
}
