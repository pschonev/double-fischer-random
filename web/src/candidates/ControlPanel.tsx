import { PRESETS, SLIDERS, sameParams } from "./controls";
import type { Params } from "./types";

interface ControlPanelProps {
  params: Params;
  onChange: (params: Params) => void;
}

export function ControlPanel({ params, onChange }: ControlPanelProps) {
  return (
    <section aria-label="Model parameters" className="space-y-2 rounded-lg border border-slate-800 bg-slate-900 p-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <h2 className="mr-1 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">Model</h2>
        {PRESETS.map((preset) => {
          const active = sameParams(params, preset.params);
          return (
            <button
              key={preset.label}
              type="button"
              aria-pressed={active}
              onClick={() => onChange(preset.params)}
              className={`h-7 rounded-md border px-2 text-xs ${
                active
                  ? "border-accent-500 bg-accent-500/25 text-slate-50"
                  : "border-slate-700 text-slate-200 hover:bg-slate-800"
              }`}
            >
              {preset.label}
            </button>
          );
        })}
      </div>
      <div className="grid grid-cols-1 gap-x-4 gap-y-2 sm:grid-cols-2 lg:grid-cols-4">
        {SLIDERS.map(({ key, label, min, max, step }) => (
          <label key={key} className="block text-xs text-slate-300">
            <span className="flex items-baseline justify-between">
              {label}
              <span className="font-mono text-slate-100 tabular-nums">{params[key]}</span>
            </span>
            <input
              type="range"
              min={min}
              max={max}
              step={step}
              value={params[key]}
              onChange={(e) => onChange({ ...params, [key]: Number(e.target.value) })}
              className="w-full accent-accent-500"
            />
          </label>
        ))}
        <label className="flex items-center gap-2 text-xs text-slate-300">
          <input
            type="checkbox"
            checked={params.includeTeam}
            onChange={(e) => onChange({ ...params, includeTeam: e.target.checked })}
            className="accent-accent-500"
          />
          Include team events
        </label>
      </div>
    </section>
  );
}
