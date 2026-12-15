import { useEffect, useRef, useState } from "react";
import { lichessEmbedUrl } from "../lichess";

/*
 * Lichess sizes its embed from the frame width and stacks move controls, FEN and PGN under the board.
 * We only want board + engine panel, so the frame keeps a size Lichess lays out without inner scrolling
 * and a wrapper crops everything below the board. Measured with the real embed on 2026-12-15:
 * - from 424 px width the board sits left of the engine panel; a frame of height width - 30 never
 *   scrolls, and BOARD_BOTTOM lists where the board ends for the measured widths (above 784 px the
 *   layout changes and the board shrinks again, so 784 is the cap);
 * - below 424 px the board fills the width and everything else stacks below it in a 1100 px frame.
 */
const BOARD_BOTTOM: readonly (readonly [number, number])[] = [
  [424, 218], [448, 237], [472, 256], [496, 274], [520, 293], [544, 311], [568, 330], [592, 349],
  [616, 372], [640, 396], [664, 420], [688, 444], [712, 468], [736, 492], [760, 516], [784, 540],
];
const NARROW_FRAME_HEIGHT = 1100;
const WIDE_FRAME_SLACK = 30;
const CROP_MARGIN = 2;

interface EmbedSize {
  width: number;
  frameHeight: number;
  cropHeight: number;
}

function embedSize(available: number): EmbedSize {
  const fit = BOARD_BOTTOM.findLast(([width]) => width <= available);
  if (!fit) return { width: available, frameHeight: NARROW_FRAME_HEIGHT, cropHeight: available + CROP_MARGIN };
  const [width, boardBottom] = fit;
  return { width, frameHeight: width - WIDE_FRAME_SLACK, cropHeight: boardBottom + CROP_MARGIN };
}

interface LichessEmbedProps {
  id: number;
  fen: string;
  bg: "dark" | "light";
}

export function LichessEmbed({ id, fen, bg }: LichessEmbedProps) {
  const box = useRef<HTMLDivElement>(null);
  const [available, setAvailable] = useState(0);

  useEffect(() => {
    const node = box.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => setAvailable(Math.floor(entry.contentRect.width)));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const size = embedSize(available);
  return (
    <div ref={box} className="w-full lg:max-w-[max(424px,calc((100vh-300px)*1.45))] mx-auto">
      <div className="mx-auto overflow-hidden rounded-lg" style={{ width: size.width, height: size.cropHeight }}>
        <iframe
          title={`Lichess analysis board for position ${id}`}
          src={lichessEmbedUrl(fen, bg)}
          loading="lazy"
          scrolling="no"
          style={{ width: size.width, height: size.frameHeight }}
          className="block"
        />
      </div>
    </div>
  );
}
