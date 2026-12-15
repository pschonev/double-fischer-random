import { ArrowDown, ArrowUp, ChevronDown, X } from "lucide-react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { ColumnSpec } from "../columns";
import { joinRange, splitList, splitRange, withFilter } from "../filters";
import { SYMMETRIES } from "../siblings";
import type { ViewState } from "../utils/urlState";
import type { UpdateView } from "../utils/useViewState";

const MENU_WIDTH = 224;
const MENU_MARGIN = 8;

const INPUT =
  "w-full min-w-0 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 placeholder-slate-500";
const MENU_BUTTON =
  "flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-slate-200 hover:bg-slate-800";

interface ColumnHeaderProps {
  spec: ColumnSpec;
  view: ViewState;
  update: UpdateView;
  configs: string[];
}

interface FilterEditorProps {
  spec: ColumnSpec;
  raw: string;
  options: string[];
  onChange: (raw: string) => void;
}

function FilterEditor({ spec, raw, options, onChange }: FilterEditorProps) {
  if (spec.filter === "range") {
    const [min, max] = splitRange(raw);
    return (
      <div className="flex items-center gap-1.5">
        <input
          type="text"
          inputMode="decimal"
          aria-label={`${spec.label} minimum`}
          placeholder="min"
          value={min}
          onChange={(e) => onChange(joinRange(e.target.value, max))}
          className={INPUT}
        />
        <span aria-hidden="true" className="text-slate-500">
          –
        </span>
        <input
          type="text"
          inputMode="decimal"
          aria-label={`${spec.label} maximum`}
          placeholder="max"
          value={max}
          onChange={(e) => onChange(joinRange(min, e.target.value))}
          className={INPUT}
        />
      </div>
    );
  }
  if (spec.filter === "list") {
    const chosen = splitList(raw);
    return (
      <div className="space-y-1">
        {options.map((option) => (
          <label key={option} className="flex items-center gap-2 text-slate-200">
            <input
              type="checkbox"
              checked={chosen.includes(option)}
              onChange={() =>
                onChange((chosen.includes(option) ? chosen.filter((c) => c !== option) : [...chosen, option]).join(","))
              }
              className="accent-accent-500"
            />
            {option}
          </label>
        ))}
      </div>
    );
  }
  return (
    <input
      type="text"
      aria-label={`${spec.label} contains`}
      placeholder="contains"
      value={raw}
      onChange={(e) => onChange(e.target.value)}
      className={`${INPUT} font-mono`}
    />
  );
}

export function ColumnHeader({ spec, view, update, configs }: ColumnHeaderProps) {
  const [anchor, setAnchor] = useState<{ top: number; left: number } | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const menuId = useId();
  const open = anchor !== null;
  const close = useCallback(() => setAnchor(null), []);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (!menu.current?.contains(target) && !trigger.current?.contains(target)) close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      close();
      trigger.current?.focus();
    };
    const first = menu.current?.querySelector("input") ?? menu.current?.querySelector("button");
    first?.focus({ preventScroll: true });
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open, close]);

  const toggle = () => {
    const rect = trigger.current?.getBoundingClientRect();
    if (open || !rect) return close();
    const preferred = spec.numeric ? rect.right - MENU_WIDTH : rect.left;
    const left = Math.min(preferred, document.documentElement.clientWidth - MENU_WIDTH - MENU_MARGIN);
    setAnchor({ top: rect.bottom + 4, left: Math.max(MENU_MARGIN, left) });
  };

  const sorted = view.sort?.id === spec.id ? (view.sort.desc ? "descending" : "ascending") : "none";
  const raw = view.filters[spec.id] ?? "";
  const sortBy = (direction: "ascending" | "descending") => {
    update({ sort: sorted === direction ? null : { id: spec.id, desc: direction === "descending" }, page: 0 });
    close();
  };
  const setFilter = (next: string) => update({ filters: withFilter(view.filters, spec.id, next), page: 0 });
  const options = spec.id === "symmetry" ? [...SYMMETRIES] : configs;

  return (
    <th
      scope="col"
      aria-sort={sorted}
      className={`border-b border-slate-800 px-1.5 py-1 font-semibold whitespace-nowrap text-slate-300 ${
        spec.numeric ? "text-right" : "text-left"
      }`}
    >
      <button
        ref={trigger}
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={toggle}
        className={`inline-flex items-center gap-0.5 rounded px-0.5 py-1 hover:text-slate-50 ${spec.numeric ? "flex-row-reverse" : ""}`}
      >
        {spec.label}
        {raw !== "" && <span title="Filtered" className="mx-0.5 h-1.5 w-1.5 rounded-full bg-accent-500" />}
        {sorted === "ascending" && <ArrowUp className="h-3 w-3" aria-hidden="true" />}
        {sorted === "descending" && <ArrowDown className="h-3 w-3" aria-hidden="true" />}
        {sorted === "none" && <ChevronDown className="h-3 w-3 opacity-40" aria-hidden="true" />}
      </button>
      {anchor && (
        <div
          ref={menu}
          id={menuId}
          role="dialog"
          aria-label={`${spec.label} options`}
          style={{ top: anchor.top, left: anchor.left, width: MENU_WIDTH }}
          className="fixed z-40 space-y-2 rounded-lg border border-slate-700 bg-slate-900 p-2 text-left text-xs font-normal whitespace-normal shadow-xl"
        >
          <div>
            <button type="button" onClick={() => sortBy("ascending")} className={MENU_BUTTON}>
              <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
              Sort ascending
              {sorted === "ascending" && <span className="ml-auto text-accent-400">on</span>}
            </button>
            <button type="button" onClick={() => sortBy("descending")} className={MENU_BUTTON}>
              <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
              Sort descending
              {sorted === "descending" && <span className="ml-auto text-accent-400">on</span>}
            </button>
          </div>
          {spec.filter !== null && (
            <div className="space-y-1.5 border-t border-slate-800 px-1 pt-2">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                {spec.id === "eval" ? "Filter, in pawns" : "Filter"}
                {raw !== "" && (
                  <button
                    type="button"
                    onClick={() => setFilter("")}
                    className="inline-flex items-center gap-0.5 text-accent-400 hover:underline"
                  >
                    <X className="h-3 w-3" aria-hidden="true" />
                    Clear
                  </button>
                )}
              </div>
              <FilterEditor spec={spec} raw={raw} options={options} onChange={setFilter} />
            </div>
          )}
        </div>
      )}
    </th>
  );
}
