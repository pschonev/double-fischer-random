import type { PositionStatus, PositionSummary } from "../api";
import { formatEval } from "../utils/format";

interface Props {
  positions: PositionSummary[] | null;
  error: string | null;
  selectedKey: string | null;
  hideRootOnly: boolean;
  onHideRootOnly: (value: boolean) => void;
  onSelect: (key: string) => void;
}

export const STATUS_LABELS: Record<PositionStatus, string> = {
  root_only: "root only",
  pruned: "pruned",
  full: "full",
};

export default function PositionList({
  positions,
  error,
  selectedKey,
  hideRootOnly,
  onHideRootOnly,
  onSelect,
}: Props) {
  const visible = (positions ?? []).filter((p) => !hideRootOnly || p.status !== "root_only");
  return (
    <section aria-label="Positions" className="rounded border border-line bg-panel">
      <div className="flex items-center justify-between border-b border-line px-2 py-1.5">
        <h2 className="font-semibold">Positions ({visible.length})</h2>
        <label className="flex items-center gap-1 text-xs">
          <input type="checkbox" checked={hideRootOnly} onChange={(e) => onHideRootOnly(e.target.checked)} />
          hide root-only
        </label>
      </div>
      {error !== null && (
        <p role="alert" className="p-2 text-danger">
          {error}
        </p>
      )}
      {positions === null && error === null && <p className="p-2 text-muted">Loading positions…</p>}
      {positions !== null && visible.length === 0 && <p className="p-2 text-muted">No positions.</p>}
      <ul className="max-h-72 overflow-y-auto">
        {visible.map((p) => (
          <li key={p.key}>
            <button
              type="button"
              aria-current={p.key === selectedKey}
              onClick={() => onSelect(p.key)}
              className={`flex w-full cursor-pointer items-center gap-2 px-2 py-1 text-left hover:bg-soft ${
                p.key === selectedKey ? "bg-soft font-semibold" : ""
              }`}
            >
              <span className="w-10 font-mono">{p.key}</span>
              <span className="w-14 font-mono tabular-nums">{formatEval(p.root_cp, p.root_mate)}</span>
              <span className="badge">{STATUS_LABELS[p.status]}</span>
              {!p.moves_known && <span className="badge">legacy</span>}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
