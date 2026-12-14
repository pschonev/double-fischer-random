import type { CompareRow } from "../api";
import { formatEval, formatNumber } from "../utils/format";
import { clampUnit } from "../utils/urlState";

interface Props {
  minBalance: number;
  minScore: number;
  standard: CompareRow | null;
  onMinBalance: (value: number) => void;
  onMinScore: (value: number) => void;
}

interface FieldProps {
  id: string;
  label: string;
  value: number;
  onChange: (value: number) => void;
}

export const STANDARD_ID = 518;
export const STANDARD_LABEL = "Standard position (518/518)";

function floorHundredths(value: number): number {
  return Math.floor(value * 100 + 1e-9) / 100;
}

export function isStandard(row: CompareRow): boolean {
  return row.position.white_id === STANDARD_ID && row.position.black_id === STANDARD_ID;
}

function CutoffField({ id, label, value, onChange }: FieldProps) {
  return (
    <div>
      <label htmlFor={id} className="mb-0.5 block">
        {label}
      </label>
      <input
        id={id}
        type="number"
        className="field w-24"
        min={0}
        max={1}
        step={0.01}
        value={value}
        onChange={(e) => {
          if (e.target.value === "" || Number.isNaN(Number(e.target.value))) return;
          onChange(clampUnit(Number(e.target.value)));
        }}
      />
    </div>
  );
}

export default function OverviewCutoffs({ minBalance, minScore, standard, onMinBalance, onMinScore }: Props) {
  const balance = standard?.balance ?? null;
  const score = standard?.values[1]?.forgiveness ?? null;
  return (
    <section aria-label="Pass cutoffs" className="space-y-2 rounded border border-line p-2">
      <h2 className="font-semibold">Pass cutoffs</h2>
      <div className="flex gap-3">
        <CutoffField id="min-balance" label="Min balance" value={minBalance} onChange={onMinBalance} />
        <CutoffField id="min-score" label="Min sharp score" value={minScore} onChange={onMinScore} />
      </div>
      <p className="text-xs text-muted">
        A position passes when it has sharpness, its balance is at least the minimum, and the New sharp score is at
        least the minimum.
      </p>
      {standard === null ? (
        <p className="text-muted">Standard position (518/518) has not been analysed yet.</p>
      ) : (
        <div className="space-y-1 rounded bg-soft p-2">
          <div className="font-semibold">{STANDARD_LABEL}</div>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 font-mono text-xs tabular-nums">
            <dt>Root eval</dt>
            <dd>{formatEval(standard.position.root_cp, standard.position.root_mate)}</dd>
            <dt>Balance</dt>
            <dd>{formatNumber(balance)}</dd>
            <dt>New sharp score</dt>
            <dd>{formatNumber(score)}</dd>
            <dt>New playability</dt>
            <dd>{formatNumber(standard.values[1]?.playability)}</dd>
            <dt>Old playability</dt>
            <dd>{formatNumber(standard.values[0]?.playability)}</dd>
          </dl>
          <button
            type="button"
            className="btn"
            disabled={balance === null || score === null}
            onClick={() => {
              if (balance === null || score === null) return;
              onMinBalance(floorHundredths(balance));
              onMinScore(floorHundredths(score));
            }}
          >
            Set cutoffs to standard values
          </button>
        </div>
      )}
    </section>
  );
}
