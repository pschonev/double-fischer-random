interface Props {
  fen: string | null;
}

interface Piece {
  file: number;
  rank: number;
  glyph: string;
  white: boolean;
}

const SQUARE = 40;
const LIGHT_SQUARE = "#f0d9b5";
const DARK_SQUARE = "#b58863";
const TEXT_VARIANT = "︎";
const GLYPHS: Record<string, string> = {
  k: "♚",
  q: "♛",
  r: "♜",
  b: "♝",
  n: "♞",
  p: "♟",
};

function parsePieces(fen: string): Piece[] {
  const pieces: Piece[] = [];
  const rows = (fen.split(" ")[0] ?? "").split("/");
  rows.forEach((row, rank) => {
    let file = 0;
    for (const char of row) {
      const empty = Number.parseInt(char, 10);
      if (!Number.isNaN(empty)) {
        file += empty;
        continue;
      }
      const glyph = GLYPHS[char.toLowerCase()];
      if (glyph !== undefined) {
        pieces.push({ file, rank, glyph: glyph + TEXT_VARIANT, white: char !== char.toLowerCase() });
      }
      file += 1;
    }
  });
  return pieces;
}

export default function Board({ fen }: Props) {
  if (fen === null) {
    return (
      <div className="flex aspect-square w-full max-w-80 items-center justify-center rounded border border-line text-muted">
        Board unavailable
      </div>
    );
  }
  const squares = Array.from({ length: 64 }, (_, i) => ({ file: i % 8, rank: Math.floor(i / 8) }));
  return (
    <svg viewBox={`0 0 ${SQUARE * 8} ${SQUARE * 8}`} className="w-full max-w-80" role="img" aria-label={`Board ${fen}`}>
      {squares.map(({ file, rank }) => (
        <rect
          key={`${file}-${rank}`}
          x={file * SQUARE}
          y={rank * SQUARE}
          width={SQUARE}
          height={SQUARE}
          fill={(file + rank) % 2 === 0 ? LIGHT_SQUARE : DARK_SQUARE}
        />
      ))}
      {parsePieces(fen).map((piece) => (
        <text
          key={`${piece.file}-${piece.rank}`}
          x={piece.file * SQUARE + SQUARE / 2}
          y={piece.rank * SQUARE + SQUARE / 2}
          fontSize={SQUARE * 0.85}
          textAnchor="middle"
          dominantBaseline="central"
          fill={piece.white ? "#ffffff" : "#111111"}
          stroke={piece.white ? "#111111" : "#eeeeee"}
          strokeWidth={0.8}
          paintOrder="stroke"
        >
          {piece.glyph}
        </text>
      ))}
    </svg>
  );
}
