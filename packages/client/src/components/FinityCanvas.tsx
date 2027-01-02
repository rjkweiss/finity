/**
 * @file Connect the React board to p5, loading sprites and converting pointer events to the
 * renderer's coordinates.
 */

import { useEffect } from 'react';
import Sketch from 'react-p5';
import type p5 from 'p5';

import type { FinityGameState, GamePiece } from '@finity/engine';
import { DisplayHandler } from '../rendering/displayHandler';
import type { GameImages } from '../rendering/displayHandler';
import type { LayoutData } from '../rendering/layout';
import type { BoardTarget } from '../rendering/moveInputHandler';
import { MoveMark } from '../rendering/moveMarks';

const PIXEL_WIDTH = 950;
const PIXEL_HEIGHT = 650;
const BG_COLOR = [0.4, 0.6, 0.5];

interface FinityCanvasProps {
  gameState: FinityGameState;
  /** Geometry for the CURRENT board size. Owned by the parent (PlayView computes it) */
  layout: LayoutData;
  movePreview?: GamePiece | null;
  /** Legal targets to highlight for the player on the clock. */
  highlightTargets?: BoardTarget[];
  /**
   * Handle a press on the board.
   *
   * @param x - Horizontal position in board pixels.
   * @param y - Vertical position in board pixels.
   * @returns No value.
   */
  onCanvasClick?: (x: number, y: number) => void;
  /**
   * Handle movement over the board.
   *
   * @param x - Horizontal position in board pixels.
   * @param y - Vertical position in board pixels.
   * @returns No value.
   */
  onCanvasMouseMove?: (x: number, y: number) => void;
  moveMarks?: readonly MoveMark[];
}

const imgs: Partial<GameImages> = {};
let displayHandler: DisplayHandler | null = null;
let p5Setup = false;

// p5 canvas event handlers are registered ONCE in setup()
/**
 * Forward the latest click callback to p5.
 *
 * @param x - Horizontal position in board pixels.
 * @param y - Vertical position in board pixels.
 * @returns No value.
 */
let clickHandlerRef: ((x: number, y: number) => void) | null = null;

/**
 * Forward the latest pointer movement callback to p5.
 *
 * @param x - Horizontal position in board pixels.
 * @param y - Vertical position in board pixels.
 * @returns No value.
 */
let moveHandlerRef: ((x: number, y: number) => void) | null = null;

/**
 * Maintain the p5 drawing surface and current React input callbacks.
 *
 * @param props - Position, layout, previews, highlights, pointer callbacks and optional move marks.
 * @returns Sketch component with preload, setup and draw handlers.
 */
const FinityCanvas = ({
  gameState,
  layout,
  movePreview,
  highlightTargets,
  onCanvasClick,
  onCanvasMouseMove,
  moveMarks,
}: FinityCanvasProps) => {
  // The p5 wiring lives in module-level singletons
  // react-p5 should remove its p5 instance when THIS component unmounts
  useEffect(() => () => {
    p5Setup = false;
    displayHandler = null;
    clickHandlerRef = null;
    moveHandlerRef = null;
  }, []);

  // Keep the once-bound p5 event closures pointed at THIS render's props
  clickHandlerRef = onCanvasClick ?? null;
  moveHandlerRef = onCanvasMouseMove ?? null;

  /**
   * Queue all board and piece images for p5 setup.
   *
   * @param p - Sketch loading the image assets.
   * @returns No value.
   */
  const preload = (p: p5) => {
    /**
     * Store one decoded sprite in the shared image table.
     *
     * @param path - Public PNG path.
     * @param key - Renderer image key.
     * @returns No value.
     */
    const load = (path: string, key: keyof GameImages) => {
      p.loadImage(path, (img: p5.Image) => {
        imgs[key] = img;
      });
    };

    load('img/center_station.png', 'cs');
    load('img/station.png', 'st');
    load('img/indicator_black_side.png', 'ind_side_b');
    load('img/indicator_white_side.png', 'ind_side_w');
    load('img/indicator_black_top.png', 'ind_top_b');
    load('img/indicator_white_top.png', 'ind_top_w');
    load('img/base_posts.png', 'bp');
    load('img/base_posts_preview.png', 'bp_prev');
    load('img/blockers.png', 'bl');
    load('img/blockers_preview.png', 'bl_prev');
    load('img/rings_small.png', 'rings_s');
    load('img/rings_small_preview.png', 'rings_s_prev');
    load('img/rings_medium.png', 'rings_m');
    load('img/rings_medium_preview.png', 'rings_m_prev');
    load('img/rings_large.png', 'rings_l');
    load('img/rings_large_preview.png', 'rings_l_prev');
    load('img/arrow_black.png', 'ab');
    load('img/arrow_black_preview.png', 'ab_prev');
    load('img/arrow_white.png', 'aw');
    load('img/arrow_white_preview.png', 'aw_prev');
  };

  /**
   * Create the canvas once, configure the renderer and bind current input handlers.
   *
   * @param p - p5 drawing instance.
   * @param canvasParentRef - Host element for the canvas.
   * @returns No value.
   */
  const setup = (p: p5, canvasParentRef: Element) => {
    if (!p5Setup) {
      p5Setup = true;

      const cnv = p.createCanvas(PIXEL_WIDTH, PIXEL_HEIGHT).parent(canvasParentRef);
      p.colorMode(p.RGB, 1);
      p.background(BG_COLOR[0], BG_COLOR[1], BG_COLOR[2]);
      p.imageMode(p.CENTER);

      displayHandler = new DisplayHandler(p, imgs as GameImages, BG_COLOR);

      // Mouse handlers bound once here. They call the latest prop via a ref-free
      // indirection: the handler passed by PlayView reads live state through the
      // orchestrator, so binding once is safe.

      // When no scaling is in effect, the ratio is exactly 1, so this is a no-op
      /**
       * Correct for CSS scaling when the displayed bounds are known.
       *
       * @param mx - Reported horizontal pointer position.
       * @param my - Reported vertical pointer position.
       * @returns Horizontal and vertical coordinates in board pixels.
       */
      const toCanvasCoords = (mx: number, my: number): [number, number] => {
        const rect = cnv.elt?.getBoundingClientRect?.();
        if (!rect || rect.width === 0 || rect.height === 0) return [mx, my];
        return [mx * (PIXEL_WIDTH / rect.width), my * (PIXEL_HEIGHT / rect.height)];
      };

      cnv.mousePressed(() => {
        const [x, y] = toCanvasCoords(p.mouseX, p.mouseY);
        clickHandlerRef?.(x, y);
      });

      cnv.mouseMoved(() => {
        const [x, y] = toCanvasCoords(p.mouseX, p.mouseY);
        moveHandlerRef?.(x, y);
      });
    }
  };

  /**
   * Render the current board, pending move and active highlights once per frame.
   *
   * @returns No value.
   */
  const draw = () => {
    if (displayHandler) {
      displayHandler.display(gameState, layout, movePreview, highlightTargets, moveMarks);
    }
  };

  return <Sketch setup={setup} draw={draw} preload={preload} />;
};

export default FinityCanvas;
