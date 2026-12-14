import { useMemo } from "react";

interface Props {
  title: string;
  values: (number | null)[];
  bins: number;
  format: (value: number) => string;
  marker?: number | null;
  markerLabel?: string;
}

interface Stats {
  n: number;
  mean: number;
  median: number;
  lo: number;
  hi: number;
  counts: number[];
}

const WIDTH = 300;
const HEIGHT = 150;
const LEFT = 30;
const RIGHT = 10;
const TOP = 8;
const BOTTOM = 24;
const TICKS = 4;

function describe(present: number[], binCount: number): Stats | null {
  const sorted = [...present].sort((a, b) => a - b);
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  if (first === undefined || last === undefined) return null;
  const constant = first === last;
  const lo = constant ? first - 0.5 : first;
  const hi = constant ? first + 0.5 : last;
  const count = constant ? 1 : binCount;
  const width = (hi - lo) / count;
  const counts = new Array<number>(count).fill(0);
  for (const v of sorted) {
    const i = Math.min(count - 1, Math.floor((v - lo) / width));
    counts[i] = (counts[i] ?? 0) + 1;
  }
  const mid = Math.floor(sorted.length / 2);
  const upper = sorted[mid] ?? first;
  const lower = sorted[mid - 1] ?? upper;
  return {
    n: sorted.length,
    mean: sorted.reduce((sum, v) => sum + v, 0) / sorted.length,
    median: sorted.length % 2 === 1 ? upper : (upper + lower) / 2,
    lo,
    hi,
    counts,
  };
}

function markerX(value: number, stats: Stats, plotW: number): number {
  const fraction = (value - stats.lo) / (stats.hi - stats.lo);
  return LEFT + Math.min(1, Math.max(0, fraction)) * plotW;
}

export default function Histogram({ title, values, bins, format, marker = null, markerLabel = "" }: Props) {
  const present = useMemo(() => values.filter((v): v is number => v !== null), [values]);
  const stats = useMemo(() => describe(present, bins), [present, bins]);
  const excluded = values.length - present.length;

  const plotW = WIDTH - LEFT - RIGHT;
  const plotH = HEIGHT - TOP - BOTTOM;
  const maxCount = Math.max(1, ...(stats?.counts ?? []));
  const markerPos = marker === null || stats === null ? null : markerX(marker, stats, plotW);

  return (
    <figure className="rounded border border-line bg-panel p-2">
      <figcaption className="mb-1 font-semibold">{title}</figcaption>
      {stats === null ? (
        <p className="py-8 text-center text-muted">No data.</p>
      ) : (
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-label={`Histogram of ${title}`}>
          <line x1={LEFT} x2={WIDTH - RIGHT} y1={TOP + plotH} y2={TOP + plotH} className="stroke-line" />
          <line x1={LEFT} x2={LEFT} y1={TOP} y2={TOP + plotH} className="stroke-line" />
          {stats.counts.map((c, i) => {
            const barW = plotW / stats.counts.length;
            const barH = (c / maxCount) * plotH;
            const a = stats.lo + ((stats.hi - stats.lo) * i) / stats.counts.length;
            const b = stats.lo + ((stats.hi - stats.lo) * (i + 1)) / stats.counts.length;
            return (
              <rect
                key={i}
                x={LEFT + i * barW + 0.5}
                y={TOP + plotH - barH}
                width={Math.max(barW - 1, 0.5)}
                height={barH}
                className="fill-accent"
              >
                <title>{`${format(a)} to ${format(b)}: ${c}`}</title>
              </rect>
            );
          })}
          {Array.from({ length: TICKS + 1 }, (_, i) => {
            const x = LEFT + (plotW * i) / TICKS;
            return (
              <g key={i}>
                <line x1={x} x2={x} y1={TOP + plotH} y2={TOP + plotH + 3} className="stroke-line" />
                <text x={x} y={HEIGHT - 8} textAnchor="middle" fontSize={9} className="fill-muted">
                  {format(stats.lo + ((stats.hi - stats.lo) * i) / TICKS)}
                </text>
              </g>
            );
          })}
          {marker !== null && markerPos !== null && (
            <g>
              <title>{`${markerLabel}: ${format(marker)}`}</title>
              <line x1={markerPos} x2={markerPos} y1={TOP} y2={TOP + plotH} strokeWidth={2} className="stroke-warn-fg" />
              <text
                x={markerPos + (markerPos > WIDTH / 2 ? -3 : 3)}
                y={TOP + 8}
                textAnchor={markerPos > WIDTH / 2 ? "end" : "start"}
                fontSize={9}
                className="fill-warn-fg"
              >
                std
              </text>
            </g>
          )}
          <text x={LEFT - 4} y={TOP + 8} textAnchor="end" fontSize={9} className="fill-muted">
            {maxCount}
          </text>
          <text x={LEFT - 4} y={TOP + plotH} textAnchor="end" fontSize={9} className="fill-muted">
            0
          </text>
        </svg>
      )}
      <p className="text-xs text-muted">
        {stats === null ? "n=0" : `n=${stats.n}, mean ${format(stats.mean)}, median ${format(stats.median)}`}
        {excluded > 0 && `, ${excluded} excluded (undefined)`}
      </p>
    </figure>
  );
}
