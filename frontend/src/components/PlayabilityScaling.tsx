import type { ColumnStats, Scaling, Shape } from "../api";
import { formatNumber } from "../utils/format";
import { MAX_CAP, scalingError } from "../utils/urlState";

interface Props {
  idPrefix: string;
  scaling: Scaling;
  stats: ColumnStats | null;
  onScaling: (scaling: Scaling) => void;
}

interface NumberFieldProps {
  id: string;
  label: string;
  value: number;
  max: number;
  onChange: (value: number) => void;
}

const SHAPES: readonly Shape[] = ["linear", "logistic"];

function stepFor(value: number): number {
  if (value >= 1) return 0.1;
  if (value >= 0.1) return 0.01;
  return 0.001;
}

function NumberField({ id, label, value, max, onChange }: NumberFieldProps) {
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
        max={max}
        step={stepFor(value)}
        value={value}
        onChange={(e) => {
          if (e.target.value === "" || Number.isNaN(Number(e.target.value))) return;
          onChange(Number(e.target.value));
        }}
      />
    </div>
  );
}

function CorrelationBar({ label, value }: { label: string; value: number | null }) {
  const width = value === null ? 0 : Math.min(1, Math.abs(value)) * 100;
  return (
    <div className="flex items-center gap-2">
      <span className="w-32">{label}</span>
      <span aria-hidden className="relative h-2 flex-1 bg-soft">
        <span className="absolute inset-y-0 left-0 bg-accent" style={{ width: `${width}%` }} />
      </span>
      <span className="w-12 text-right font-mono tabular-nums">{formatNumber(value, 2)}</span>
    </div>
  );
}

export default function PlayabilityScaling({ idPrefix, scaling, stats, onScaling }: Props) {
  const error = scalingError(scaling);
  return (
    <fieldset className="space-y-2 rounded border border-line p-2">
      <legend className="px-1 font-semibold">Playability scaling</legend>
      <div>
        <label htmlFor={`${idPrefix}-shape`} className="mb-0.5 block">
          Shape
        </label>
        <select
          id={`${idPrefix}-shape`}
          className="field w-full"
          value={scaling.shape}
          onChange={(e) => onScaling({ ...scaling, shape: e.target.value === "logistic" ? "logistic" : "linear" })}
        >
          {SHAPES.map((shape) => (
            <option key={shape} value={shape}>
              {shape}
            </option>
          ))}
        </select>
      </div>
      <div className="flex gap-3">
        <NumberField
          id={`${idPrefix}-good`}
          label="good (score 1 at or below)"
          value={scaling.good}
          max={MAX_CAP}
          onChange={(good) => onScaling({ ...scaling, good })}
        />
        <NumberField
          id={`${idPrefix}-cap`}
          label="cap (score 0 at or above)"
          value={scaling.cap}
          max={MAX_CAP}
          onChange={(cap) => onScaling({ ...scaling, cap })}
        />
      </div>
      {error !== null && (
        <p role="alert" className="text-danger">
          {error}
        </p>
      )}
      <div className="space-y-1" aria-label="Influence on playability">
        <div className="text-xs text-muted">Spearman with playability</div>
        <CorrelationBar label="balance r" value={stats?.corr_balance ?? null} />
        <CorrelationBar label="sharpness score r" value={stats?.corr_forgiveness ?? null} />
        <p className="text-xs text-muted">
          A balanced contribution means both bars are similar. If balance is near 1 and the sharpness score near 0,
          the sharpness score does not influence the result.
        </p>
      </div>
    </fieldset>
  );
}
