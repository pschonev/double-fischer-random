import type { AnalysisResponse, ParamSpec, ParamValue, Params, VariantInfo } from "../api";
import { formatNumber } from "../utils/format";

interface Props {
  variants: VariantInfo[] | null;
  error: string | null;
  variantName: string | null;
  params: Params | null;
  result: AnalysisResponse | null;
  loading: boolean;
  analysisError: string | null;
  colorBy: string;
  onVariant: (name: string) => void;
  onParam: (key: string, value: ParamValue) => void;
  onReset: () => void;
  onColorBy: (key: string) => void;
}

interface ControlProps {
  spec: ParamSpec;
  value: ParamValue;
  onChange: (value: ParamValue) => void;
  idPrefix?: string;
}

const SCORES = [
  { key: "white", label: "White" },
  { key: "black", label: "Black" },
  { key: "total", label: "Total" },
] as const;

function decimalsOf(spec: ParamSpec): number {
  if (spec.kind === "int") return 0;
  return String(spec.step ?? 0.01).split(".")[1]?.length ?? 0;
}

export function ParamControl({ spec, value, onChange, idPrefix = "param" }: ControlProps) {
  const id = `${idPrefix}-${spec.key}`;
  const help = spec.help !== null && <p className="text-xs text-muted">{spec.help}</p>;

  if (spec.kind === "bool") {
    return (
      <div>
        <label htmlFor={id} className="flex items-center gap-2">
          <input id={id} type="checkbox" checked={value === true} onChange={(e) => onChange(e.target.checked)} />
          {spec.label}
        </label>
        {help}
      </div>
    );
  }

  if (spec.kind === "choice") {
    return (
      <div>
        <label htmlFor={id} className="mb-0.5 block">
          {spec.label}
        </label>
        <select id={id} className="field w-full" value={String(value)} onChange={(e) => onChange(e.target.value)}>
          {(spec.options ?? []).map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
        {help}
      </div>
    );
  }

  const decimals = decimalsOf(spec);
  const numeric = typeof value === "number" ? value : Number(spec.default);
  return (
    <div>
      <label htmlFor={id} className="mb-0.5 flex justify-between">
        <span>{spec.label}</span>
        <span className="font-mono tabular-nums">{numeric.toFixed(decimals)}</span>
      </label>
      <input
        id={id}
        type="range"
        className="w-full accent-accent"
        min={spec.min ?? 0}
        max={spec.max ?? 1}
        step={spec.step ?? 1}
        value={numeric}
        onChange={(e) => onChange(Number(Number(e.target.value).toFixed(decimals)))}
      />
      {help}
    </div>
  );
}

export default function VariantPanel({
  variants,
  error,
  variantName,
  params,
  result,
  loading,
  analysisError,
  colorBy,
  onVariant,
  onParam,
  onReset,
  onColorBy,
}: Props) {
  const variant = variants?.find((v) => v.name === variantName) ?? null;
  return (
    <section aria-label="Variant" className="space-y-3 rounded border border-line bg-panel p-2">
      <h2 className="font-semibold">Sharpness variant</h2>
      {error !== null && (
        <p role="alert" className="text-danger">
          {error}
        </p>
      )}
      {variants === null && error === null && <p className="text-muted">Loading variants…</p>}
      {variants !== null && (
        <div>
          <label htmlFor="variant-select" className="mb-0.5 block">
            Variant
          </label>
          <select
            id="variant-select"
            className="field w-full"
            value={variantName ?? ""}
            onChange={(e) => onVariant(e.target.value)}
          >
            {variants.map((v) => (
              <option key={v.name} value={v.name}>
                {v.label}
              </option>
            ))}
          </select>
          {variant !== null && <p className="mt-1 text-xs text-muted">{variant.description}</p>}
        </div>
      )}
      {variant !== null &&
        params !== null &&
        variant.params.map((spec) => (
          <ParamControl
            key={spec.key}
            spec={spec}
            value={params[spec.key] ?? spec.default}
            onChange={(value) => onParam(spec.key, value)}
          />
        ))}
      {variant !== null && (
        <button type="button" className="btn" onClick={onReset}>
          Reset to defaults
        </button>
      )}

      <div className={`grid grid-cols-3 gap-2 text-center ${loading ? "opacity-60" : ""}`} aria-live="polite">
        {SCORES.map(({ key, label }) => (
          <div key={key} className="rounded border border-line p-1">
            <div className="text-xs text-muted">{label}</div>
            <div className="font-mono text-xl tabular-nums">{formatNumber(result?.[key])}</div>
          </div>
        ))}
      </div>
      {loading && <p className="text-xs text-muted">Updating…</p>}
      {analysisError !== null && (
        <p role="alert" className="text-danger">
          {analysisError}
        </p>
      )}

      <div>
        <label htmlFor="color-by" className="mb-0.5 block">
          Colour nodes by
        </label>
        <select
          id="color-by"
          className="field w-full"
          value={colorBy}
          disabled={result === null}
          onChange={(e) => onColorBy(e.target.value)}
        >
          {(result?.metrics ?? []).map((m) => (
            <option key={m.key} value={m.key}>
              {m.label}
            </option>
          ))}
        </select>
      </div>
    </section>
  );
}
