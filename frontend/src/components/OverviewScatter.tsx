export interface ScatterPoint {
  key: string;
  x: number;
  y: number;
}

interface Props {
  points: ScatterPoint[];
  xLabel: string;
  yLabel: string;
  hoverKey: string | null;
  selectedKey: string | null;
  standardKey: string | null;
  standardLabel: string;
  onHover: (key: string | null) => void;
  onSelect: (key: string) => void;
}

const SIZE = 340;
const LEFT = 46;
const RIGHT = 12;
const TOP = 12;
const BOTTOM = 40;
const TICKS = 4;
const MIN_POINTS = 2;
const DOMAIN_STEP = 0.05;
const MIN_DOMAIN = 0.05;

function domainMax(values: number[]): number {
  const top = Math.max(0, ...values);
  return Math.max(MIN_DOMAIN, Math.ceil(top / DOMAIN_STEP - 1e-9) * DOMAIN_STEP);
}

export default function OverviewScatter({
  points,
  xLabel,
  yLabel,
  hoverKey,
  selectedKey,
  standardKey,
  standardLabel,
  onHover,
  onSelect,
}: Props) {
  if (points.length < MIN_POINTS) {
    return <p className="text-muted">Need at least 2 positions with both values to plot.</p>;
  }
  const plotW = SIZE - LEFT - RIGHT;
  const plotH = SIZE - TOP - BOTTOM;
  const xMax = domainMax(points.map((p) => p.x));
  const yMax = domainMax(points.map((p) => p.y));
  const sx = (v: number) => LEFT + (v / xMax) * plotW;
  const sy = (v: number) => TOP + plotH - (v / yMax) * plotH;
  const active = (p: ScatterPoint) => p.key === hoverKey || p.key === selectedKey;
  const isStandardKey = (p: ScatterPoint) => Number(p.key === standardKey);
  const ordered = [...points].sort(
    (a, b) => Number(active(a)) - Number(active(b)) || isStandardKey(a) - isStandardKey(b),
  );
  const fractions = Array.from({ length: TICKS + 1 }, (_, i) => i / TICKS);

  return (
    <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="h-auto w-full" role="img" aria-label={`${yLabel} versus ${xLabel}`}>
      {fractions.map((f) => (
        <g key={f}>
          <line x1={sx(f * xMax)} x2={sx(f * xMax)} y1={TOP} y2={TOP + plotH} className="stroke-line" opacity={0.5} />
          <line x1={LEFT} x2={LEFT + plotW} y1={sy(f * yMax)} y2={sy(f * yMax)} className="stroke-line" opacity={0.5} />
          <text x={sx(f * xMax)} y={TOP + plotH + 14} textAnchor="middle" fontSize={10} className="fill-muted">
            {(f * xMax).toFixed(2)}
          </text>
          <text x={LEFT - 6} y={sy(f * yMax) + 3} textAnchor="end" fontSize={10} className="fill-muted">
            {(f * yMax).toFixed(2)}
          </text>
        </g>
      ))}
      <rect x={LEFT} y={TOP} width={plotW} height={plotH} fill="none" className="stroke-line" />
      <text x={LEFT + plotW / 2} y={SIZE - 6} textAnchor="middle" fontSize={11} className="fill-fg">
        {xLabel}
      </text>
      <text
        x={12}
        y={TOP + plotH / 2}
        textAnchor="middle"
        fontSize={11}
        className="fill-fg"
        transform={`rotate(-90 12 ${TOP + plotH / 2})`}
      >
        {yLabel}
      </text>
      {ordered.map((p) => {
        const cx = sx(p.x);
        const cy = sy(p.y);
        const isStandard = p.key === standardKey;
        const half = active(p) ? 9 : 6;
        const handlers = {
          onMouseEnter: () => onHover(p.key),
          onMouseLeave: () => onHover(null),
          onClick: () => onSelect(p.key),
        };
        const title = `${isStandard ? `${standardLabel} ` : ""}${p.key}: x ${p.x.toFixed(4)}, y ${p.y.toFixed(4)}`;
        if (isStandard) {
          return (
            <polygon
              key={p.key}
              points={`${cx},${cy - half} ${cx + half},${cy} ${cx},${cy + half} ${cx - half},${cy}`}
              className="cursor-pointer fill-warn-fg stroke-fg"
              strokeWidth={2}
              {...handlers}
            >
              <title>{title}</title>
            </polygon>
          );
        }
        return (
          <circle
            key={p.key}
            cx={cx}
            cy={cy}
            r={active(p) ? 7 : 4}
            className={`cursor-pointer fill-accent ${active(p) ? "stroke-fg" : ""}`}
            strokeWidth={active(p) ? 2 : 0}
            opacity={active(p) ? 1 : 0.7}
            {...handlers}
          >
            <title>{title}</title>
          </circle>
        );
      })}
    </svg>
  );
}
