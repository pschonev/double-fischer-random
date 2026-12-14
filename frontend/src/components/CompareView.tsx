import { useEffect, useMemo, useState } from "react";
import { fetchCompare, messageOf } from "../api";
import type { CompareColumnRequest, CompareResponse, CompareRow, CompareValue } from "../api";
import { correlationColors } from "../utils/colors";
import { formatEval, formatNumber, rootSortValue } from "../utils/format";

interface Props {
  columns: CompareColumnRequest[];
  canAdd: boolean;
  onAdd: () => void;
  onRemove: (index: number) => void;
  onOpen: (key: string, column: CompareColumnRequest) => void;
}

type Measure = keyof CompareValue;
type SortKey = "root" | number;

export const MAX_COLUMNS = 8;
const MEASURES: readonly Measure[] = ["total", "white", "black"];

function paramsText(column: CompareColumnRequest): string {
  return Object.entries(column.params)
    .map(([key, value]) => `${key}=${value}`)
    .join(", ");
}

function sortValue(row: CompareRow, sortBy: SortKey, measure: Measure): number | null {
  if (sortBy === "root") return rootSortValue(row.position);
  return row.values[sortBy]?.[measure] ?? null;
}

function sortRows(rows: CompareRow[], sortBy: SortKey | null, descending: boolean, measure: Measure): CompareRow[] {
  if (sortBy === null) return rows;
  const direction = descending ? -1 : 1;
  return [...rows].sort((a, b) => {
    const va = sortValue(a, sortBy, measure);
    const vb = sortValue(b, sortBy, measure);
    if (va === null && vb === null) return 0;
    if (va === null) return 1;
    if (vb === null) return -1;
    return (va - vb) * direction;
  });
}

export default function CompareView({ columns, canAdd, onAdd, onRemove, onOpen }: Props) {
  const [response, setResponse] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [measure, setMeasure] = useState<Measure>("total");
  const [sortBy, setSortBy] = useState<SortKey | null>(null);
  const [descending, setDescending] = useState(true);

  useEffect(() => {
    if (columns.length === 0) {
      setResponse(null);
      setError(null);
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    fetchCompare(columns, controller.signal)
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
    return () => controller.abort();
  }, [columns]);

  const aligned = response !== null && response.columns.length === columns.length ? response : null;
  const rows = useMemo(
    () => sortRows(aligned?.rows ?? [], sortBy, descending, measure),
    [aligned, sortBy, descending, measure],
  );

  const toggleSort = (key: SortKey) => {
    if (sortBy === key) {
      setDescending(!descending);
      return;
    }
    setSortBy(key);
    setDescending(true);
  };

  const open = (key: string, index: number) => {
    const column = columns[index];
    if (column !== undefined) onOpen(key, column);
  };

  const ariaSort = (key: SortKey) => {
    if (sortBy !== key) return "none";
    return descending ? "descending" : "ascending";
  };

  const sortMark = (key: SortKey) => (sortBy === key ? (descending ? " ▼" : " ▲") : "");
  const labelOf = (index: number) => aligned?.columns[index]?.label ?? columns[index]?.variant ?? "";

  return (
    <div className="h-full space-y-4 overflow-auto p-4">
      <section aria-label="Compare columns" className="rounded border border-line bg-panel p-3">
        <div className="mb-2 flex items-center gap-3">
          <h2 className="font-semibold">
            Columns ({columns.length}/{MAX_COLUMNS})
          </h2>
          <button
            type="button"
            className="btn"
            disabled={!canAdd || columns.length >= MAX_COLUMNS}
            onClick={onAdd}
          >
            Add current variant settings as column
          </button>
        </div>
        {columns.length === 0 && (
          <p className="text-muted">No columns yet. Choose a variant in the Tree tab and add it here.</p>
        )}
        <ol className="space-y-1">
          {columns.map((column, i) => (
            <li key={`${i}-${JSON.stringify(column)}`} className="flex items-center gap-2">
              <span className="font-mono text-muted">{i + 1}.</span>
              <span className="font-semibold">{labelOf(i)}</span>
              <span className="truncate font-mono text-xs text-muted" title={paramsText(column)}>
                {column.variant}: {paramsText(column)}
              </span>
              <button
                type="button"
                className="btn ml-auto"
                aria-label={`Remove column ${i + 1}`}
                onClick={() => onRemove(i)}
              >
                Remove
              </button>
            </li>
          ))}
        </ol>
      </section>

      {loading && <p className="text-muted">Loading comparison…</p>}
      {error !== null && (
        <p role="alert" className="text-danger">
          {error}
        </p>
      )}

      {aligned !== null && (
        <section aria-label="Comparison table" className="rounded border border-line bg-panel">
          <div className="flex items-center gap-2 border-b border-line p-2">
            <label htmlFor="measure-select">Show</label>
            <select
              id="measure-select"
              className="field"
              value={measure}
              onChange={(e) => setMeasure(e.target.value as Measure)}
            >
              {MEASURES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <span className="text-muted">{aligned.rows.length} positions. Click a value to open it in the Tree tab.</span>
          </div>
          <div className="max-h-[32rem] overflow-auto">
            <table className="w-full">
              <thead className="sticky top-0 bg-panel">
                <tr>
                  <th className="cell" aria-sort={ariaSort("root")}>
                    <button type="button" onClick={() => toggleSort("root")}>
                      Position / root eval{sortMark("root")}
                    </button>
                  </th>
                  {columns.map((column, i) => (
                    <th
                      key={`${i}-${JSON.stringify(column)}`}
                      className="cell"
                      aria-sort={ariaSort(i)}
                      title={labelOf(i)}
                    >
                      <button type="button" onClick={() => toggleSort(i)}>
                        {i + 1}. {labelOf(i)}
                        {sortMark(i)}
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.position.key} className="border-t border-line hover:bg-soft">
                    <td className="cell">
                      <button type="button" className="font-mono" onClick={() => open(row.position.key, 0)}>
                        {row.position.key}
                      </button>{" "}
                      <span className="font-mono text-muted">
                        {formatEval(row.position.root_cp, row.position.root_mate)}
                      </span>
                    </td>
                    {columns.map((column, i) => (
                      <td key={`${i}-${JSON.stringify(column)}`} className="cell">
                        <button
                          type="button"
                          className="font-mono tabular-nums"
                          onClick={() => open(row.position.key, i)}
                        >
                          {formatNumber(row.values[i]?.[measure])}
                        </button>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {aligned !== null && aligned.columns.length > 1 && (
        <section aria-label="Correlation matrix" className="rounded border border-line bg-panel p-3">
          <h2 className="mb-1 font-semibold">Spearman correlation of total sharpness</h2>
          <div
            className="grid gap-px"
            style={{ gridTemplateColumns: `minmax(8rem, auto) repeat(${aligned.columns.length}, minmax(5rem, 1fr))` }}
          >
            <div />
            {aligned.columns.map((column, j) => (
              <div key={`h-${j}`} className="truncate px-1 text-center text-xs text-muted" title={column.label}>
                {j + 1}. {column.label}
              </div>
            ))}
            {aligned.columns.map((column, i) => (
              <div key={`r-${i}`} className="contents">
                <div className="truncate pr-2 text-xs text-muted" title={column.label}>
                  {i + 1}. {column.label}
                </div>
                {aligned.columns.map((other, j) => {
                  const value = aligned.correlations[i]?.[j] ?? null;
                  return (
                    <div
                      key={`c-${i}-${j}`}
                      className="py-1 text-center font-mono tabular-nums"
                      style={correlationColors(value)}
                      title={`${column.label} vs ${other.label}`}
                    >
                      {formatNumber(value, 2)}
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
