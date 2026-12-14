import { hierarchy, tree } from "d3-hierarchy";
import type { HierarchyPointLink, HierarchyPointNode } from "d3-hierarchy";
import { useEffect, useMemo, useRef } from "react";
import type { KeyboardEvent } from "react";
import type { MetricInfo, MetricKind, PositionSummary, TreeNodeDTO } from "../api";
import {
  FLAG_FALSE,
  FLAG_TRUE,
  NULL_FILL,
  SCALAR_GRADIENT,
  SCORE_GRADIENT,
  metricFill,
} from "../utils/colors";
import { formatEval, formatNumber } from "../utils/format";

interface Props {
  root: TreeNodeDTO;
  position: PositionSummary;
  metrics: MetricInfo[];
  colorBy: string;
  selectedId: number;
  pathIds: ReadonlySet<number>;
  onSelect: (id: number) => void;
}

interface Layout {
  nodes: HierarchyPointNode<TreeNodeDTO>[];
  links: HierarchyPointLink<TreeNodeDTO>[];
  minX: number;
  maxX: number;
  maxY: number;
  maxDepth: number;
}

const ROW_HEIGHT = 22;
const COLUMN_WIDTH = 190;
const PAD_X = 24;
const PAD_Y = 24;
const RIGHT_SPACE = 90;
const NODE_RADIUS = 7;
const REACH_SCALE = 6;
const LEGACY_BANNER =
  "Legacy file: move labels are each node's best reply, not the move that led there; boards are unavailable below the root.";

function computeLayout(root: TreeNodeDTO): Layout {
  const laidOut = tree<TreeNodeDTO>().nodeSize([ROW_HEIGHT, COLUMN_WIDTH])(
    hierarchy<TreeNodeDTO>(root, (d) => d.children),
  );
  const nodes = laidOut.descendants();
  let minX = 0;
  let maxX = 0;
  let maxY = 0;
  let maxDepth = 0;
  for (const n of nodes) {
    minX = Math.min(minX, n.x);
    maxX = Math.max(maxX, n.x);
    maxY = Math.max(maxY, n.y);
    maxDepth = Math.max(maxDepth, n.data.depth);
  }
  return { nodes, links: laidOut.links(), minX, maxX, maxY, maxDepth };
}

function scalarMax(nodes: HierarchyPointNode<TreeNodeDTO>[], key: string): number {
  let max = 0;
  for (const n of nodes) {
    const value = n.data.metrics[key];
    if (typeof value === "number") max = Math.max(max, value);
  }
  return max;
}

function Legend({ kind, max }: { kind: MetricKind; max: number }) {
  if (kind === "flag") {
    const swatches = [
      { label: "true", color: FLAG_TRUE },
      { label: "false", color: FLAG_FALSE },
      { label: "none", color: NULL_FILL },
    ];
    return (
      <div className="flex items-center gap-3 text-xs text-muted">
        {swatches.map((s) => (
          <span key={s.label} className="flex items-center gap-1">
            <span className="inline-block h-3 w-3 rounded-full border border-line" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
    );
  }
  const isScore = kind === "score";
  return (
    <div className="flex items-center gap-1 text-xs text-muted">
      <span>0</span>
      <span
        className="inline-block h-3 w-32 rounded border border-line"
        style={{ background: isScore ? SCORE_GRADIENT : SCALAR_GRADIENT }}
      />
      <span>{isScore ? "1" : formatNumber(max, 3)}</span>
    </div>
  );
}

export default function TreeView({ root, position, metrics, colorBy, selectedId, pathIds, onSelect }: Props) {
  const layout = useMemo(() => computeLayout(root), [root]);
  const kind = metrics.find((m) => m.key === colorBy)?.kind ?? "score";
  const max = useMemo(() => scalarMax(layout.nodes, colorBy), [layout, colorBy]);
  const containerRef = useRef<HTMLDivElement>(null);
  const rootY = PAD_Y - layout.minX;

  useEffect(() => {
    const el = containerRef.current;
    if (el === null) return;
    el.scrollTop = Math.max(0, rootY - el.clientHeight / 2);
  }, [rootY]);

  const px = (n: HierarchyPointNode<TreeNodeDTO>) => n.y + PAD_X;
  const py = (n: HierarchyPointNode<TreeNodeDTO>) => n.x - layout.minX + PAD_Y;
  const width = layout.maxY + PAD_X + RIGHT_SPACE;
  const height = layout.maxX - layout.minX + PAD_Y * 2;

  const selectOnKey = (event: KeyboardEvent<SVGGElement>, id: number) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    onSelect(id);
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel px-3 py-1.5">
        <span>
          <span className="font-mono font-semibold">{position.key}</span>{" "}
          <span className="font-mono text-xs text-muted">
            {position.white} / {position.black}
          </span>
        </span>
        <Legend kind={kind} max={max} />
      </div>
      {!position.moves_known && (
        <p role="note" className="bg-warn-bg px-3 py-1.5 text-warn-fg">
          {LEGACY_BANNER}
        </p>
      )}
      <div ref={containerRef} className="min-h-0 flex-1 overflow-auto">
        <svg width={width} height={height} role="group" aria-label="Analysis tree">
          {layout.links.map((link) => {
            const x0 = px(link.source);
            const y0 = py(link.source);
            const x1 = px(link.target);
            const y1 = py(link.target);
            const mid = (x0 + x1) / 2;
            const reach = link.target.data.metrics.reach;
            const onPath = pathIds.has(link.target.data.id);
            const strokeWidth = typeof reach === "number" ? Math.max(1, reach * REACH_SCALE) : 1.5;
            const san = link.target.data.san;
            return (
              <g key={link.target.data.id}>
                <path
                  d={`M${x0},${y0} C${mid},${y0} ${mid},${y1} ${x1},${y1}`}
                  fill="none"
                  strokeWidth={strokeWidth}
                  strokeOpacity={onPath ? 1 : 0.55}
                  className={onPath ? "stroke-accent" : "stroke-muted"}
                />
                {san !== null && (
                  <text
                    x={mid}
                    y={(y0 + y1) / 2 - 4}
                    fontSize={11}
                    textAnchor="middle"
                    strokeWidth={3}
                    paintOrder="stroke"
                    className="fill-fg stroke-bg [stroke-linejoin:round]"
                  >
                    {san}
                  </text>
                )}
              </g>
            );
          })}
          {layout.nodes.map((n) => {
            const d = n.data;
            const selected = d.id === selectedId;
            const pruned = d.depth < layout.maxDepth && d.children.length === 0;
            const label = formatEval(d.eval_cp, d.mate);
            return (
              <g
                key={d.id}
                transform={`translate(${px(n)},${py(n)})`}
                role="button"
                tabIndex={0}
                aria-pressed={selected}
                aria-label={`Node ${d.id}, depth ${d.depth}, eval ${label}`}
                className="cursor-pointer"
                onClick={() => onSelect(d.id)}
                onKeyDown={(e) => selectOnKey(e, d.id)}
              >
                <circle
                  r={NODE_RADIUS}
                  fill={metricFill(kind, d.metrics[colorBy], max)}
                  strokeWidth={selected ? 3 : 1.5}
                  strokeDasharray={pruned ? "3 2" : undefined}
                  className={selected ? "stroke-accent" : "stroke-fg"}
                />
                <text
                  x={NODE_RADIUS + 4}
                  y={4}
                  fontSize={11}
                  strokeWidth={3}
                  paintOrder="stroke"
                  className="fill-fg stroke-bg [stroke-linejoin:round]"
                >
                  {label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
