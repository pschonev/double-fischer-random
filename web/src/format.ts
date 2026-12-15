/** Root eval as shown in the table: "+0.12", "-0.30", mate as "#3" or "#-3". */
export function formatEval(cp: number | null, mate: number | null): string {
  if (mate !== null) return `#${mate}`;
  if (cp === null) return "—";
  const pawns = (cp / 100).toFixed(2);
  return cp > 0 ? `+${pawns}` : pawns;
}

export function formatScore(value: number | null): string {
  return value === null ? "—" : value.toFixed(2);
}

export function formatDate(iso: string | null): string {
  return iso === null ? "—" : iso.slice(0, 10);
}

export function formatDateTime(iso: string): string {
  return iso.replace("T", " ").slice(0, 16) + " UTC";
}
