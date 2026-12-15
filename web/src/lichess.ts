const underscored = (fen: string): string => fen.replaceAll(" ", "_");

/**
 * Embedded analysis board. To verify in a browser: whether the embed honours Chess960 castling
 * rights for these X-FEN positions. `lichessAnalysisUrl` is the guaranteed fallback.
 */
export function lichessEmbedUrl(fen: string, bg: "dark" | "light"): string {
  return `https://lichess.org/embed/analysis?fen=${underscored(fen)}&color=white&theme=auto&bg=${bg}`;
}

export function lichessAnalysisUrl(fen: string): string {
  return `https://lichess.org/analysis/chess960/${underscored(fen)}`;
}
