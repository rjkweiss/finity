/** @file Draw the board, pieces, movement annotations and human input previews on a p5 canvas. */

import type p5 from 'p5';
import type {
  FinityGameState,
  ArrowState,
  BlockerState,
  RingState,
  StationName,
  PlayerColor,
  GamePiece,
} from '@finity/engine';
import type { LayoutData } from './layout';
import type { BoardTarget } from './moveInputHandler';
import { MoveMark } from './moveMarks';

export interface GameImages {
  cs: p5.Image;        // center station
  st: p5.Image;        // station
  ind_side_b: p5.Image;
  ind_side_w: p5.Image;
  ind_top_b: p5.Image;
  ind_top_w: p5.Image;
  bp: p5.Image;        // base posts sprite
  bp_prev: p5.Image;
  bl: p5.Image;        // blockers sprite
  bl_prev: p5.Image;
  rings_s: p5.Image;
  rings_s_prev: p5.Image;
  rings_m: p5.Image;
  rings_m_prev: p5.Image;
  rings_l: p5.Image;
  rings_l_prev: p5.Image;
  ab: p5.Image;        // arrow black
  ab_prev: p5.Image;
  aw: p5.Image;        // arrow white
  aw_prev: p5.Image;
}

const COLOR_CROPS: Record<string, [number, number, number, number]> = {
  red: [0, 0, 300, 300],
  cyan: [300, 300, 300, 300],
  purple: [0, 300, 300, 300],
  yellow: [300, 0, 300, 300],
};

const ROTATIONS: Record<string, number> = {
  up: 0,
  up_right: 1.1,
  up_left: -1.1,
  down_right: Math.PI - 1.1,
  down_left: Math.PI + 1.1,
  down: Math.PI,
};

export class DisplayHandler {
  private p: p5;
  private imgs: GameImages;
  private bgColor: number[];
  /** Board scale from the current layout (see LayoutData.scale). Fixed-size pieces
   *  (rings, posts, arrows, blockers, highlights, labels) multiply by this so they
   *  stay proportional to the stations on shrunk 3p/4p boards. */
  private scale = 1;

  /**
   * Apply the current board scale to a reference measurement.
   *
   * @param n - Length at scale one.
   * @returns Length in rendered pixels.
   */
  private sz(n: number): number {
    return n * this.scale;
  }

  /**
   * Connect a drawing context to the loaded sprite set.
   *
   * @param p5Instance - Active p5 sketch.
   * @param imgs - Decoded board and piece images.
   * @param bgColor - Grayscale, RGB or RGBA components used to clear each frame.
   */
  constructor(p5Instance: p5, imgs: GameImages, bgColor: number[]) {
    this.p = p5Instance;
    this.imgs = imgs;
    this.bgColor = bgColor;
  }

  /**
   * Clear the canvas and layer board, move marks, legal targets and preview in that order.
   *
   * @param state - Position to render.
   * @param layout - Shared station and slot geometry for this board.
   * @param movePreview - Optional ghost piece.
   * @param highlights - Current clickable board targets.
   * @param marks - Last-move and hover annotations.
   * @returns No value.
   */
  display(
    state: FinityGameState,
    layout: LayoutData,
    movePreview?: GamePiece | null,
    highlights?: readonly BoardTarget[],
    marks?: readonly MoveMark[],
  ): void {
    this.scale = layout.scale ?? 1;
    // p5.background overloads don't accept a plain number[] spread in TS, so handle by length
    if (this.bgColor.length === 1) {
      this.p.background(this.bgColor[0]);
    } else if (this.bgColor.length === 3) {
      this.p.background(this.bgColor[0], this.bgColor[1], this.bgColor[2]);
    } else if (this.bgColor.length >= 4) {
      this.p.background(this.bgColor[0], this.bgColor[1], this.bgColor[2], this.bgColor[3]);
    } else {
      // fallback
      this.p.background(0);
    }
    this.drawBoard(state, layout);
    if (marks && marks.length > 0) {
      this.drawMoveMarks(marks, layout);
    }
    if (highlights && highlights.length > 0) {
      this.drawHighlights(highlights, layout);
    }
    if (movePreview) {
      this.drawMovePreview(movePreview, state, layout);
    }
  }

  /**
   * Mark selectable stations and slots for the active player.
   *
   * @param targets - Legal click targets.
   * @param layout - Shared station and slot geometry for this board.
   * @returns No value.
   */
  private drawHighlights(targets: readonly BoardTarget[], layout: LayoutData): void {
    const p = this.p;
    p.push();
    p.noFill();
    p.strokeWeight(Math.max(1.5, this.sz(3)));
    p.stroke(1, 0.82, 0.15, 0.95); // gold
    for (const t of targets) {
      let pos: [number, number] | null | undefined;
      let d: number;
      if (t.kind === 'station') {
        pos = layout.stationPositions[t.station];
        d = this.sz(70);
      } else {
        pos = layout.slotLayouts[t.slotId]?.midpoint;
        d = this.sz(34);
      }
      if (!pos) continue;
      p.ellipse(pos[0], pos[1], d, d);
    }
    p.pop();
  }
  /** Marks for the last move (pulsing) and a hovered move-log line (solid).
   *  Colours in colorMode(RGB, 1); magenta and white stay distinct from the
   *  gold legal-target rings. */
  private static readonly LAST_MOVE: [number, number, number] = [1, 0.4, 0.8];
  private static readonly HOVER: [number, number, number] = [1, 1, 1];

  /**
   * Resolve a mark to its drawing position.
   *
   * @param t - Board target to locate.
   * @param layout - Shared station and slot geometry for this board.
   * @returns Center or midpoint, or undefined without geometry.
   */
  private targetPos(t: BoardTarget, layout: LayoutData): [number, number] | undefined {
    const pos = t.kind === 'station' ? layout.stationPositions[t.station] : layout.slotLayouts[t.slotId]?.midpoint;
    return pos ?? undefined;
  }

  /**
   * Annotate recent and hovered actions, including direction, removals and blocker origins.
   *
   * @param marks - Move annotations in draw order.
   * @param layout - Shared station and slot geometry for this board.
   * @returns No value.
   */
  private drawMoveMarks(marks: readonly MoveMark[], layout: LayoutData): void {
    const p = this.p;

    // slow pulse for the last move
    const pulse = 0.5 + 0.5 * Math.sin(p.millis() / 260);

    for (const m of marks) {
      const pos = this.targetPos(m.target, layout);
      if (!pos) continue;
      const hover = m.style === 'hover';
      const [r, g, b] = hover ? DisplayHandler.HOVER : DisplayHandler.LAST_MOVE;
      const alpha = hover ? 1 : 0.35 + 0.6 * pulse;
      const d = this.sz(m.target.kind === 'station' ? 82 : 42);

      p.push();
      p.noFill();
      p.stroke(r, g, b, alpha);
      p.strokeWeight(Math.max(1.5, hover ? this.sz(4) : this.sz(2.5 + 2 * pulse)));
      p.ellipse(pos[0], pos[1], d, d);

      if (m.removal) {
        // nothing is left on the board to see, so mark the empty slot
        const k = d * 0.3;
        p.line(pos[0] - k, pos[1] - k, pos[0] + k, pos[1] + k);
        p.line(pos[0] - k, pos[1] + k, pos[0] + k, pos[1] - k);
      }

      if (m.origin) {
        // a blocker that moved: dashed line from the slot it left
        const o = this.targetPos(m.origin, layout);
        if (o) {
          const ctx = (p as unknown as { drawingContext: CanvasRenderingContext2D }).drawingContext;
          ctx.setLineDash([this.sz(5), this.sz(5)]);
          p.line(o[0], o[1], pos[0], pos[1]);
          ctx.setLineDash([]);
        }
      }

      if (m.direction) {
        const from = layout.stationPositions[m.direction.from];
        const to = layout.stationPositions[m.direction.to];
        if (from && to) {
          // arrow head just outside the ring, pointing the way the arrow points
          const dx = to[0] - from[0];
          const dy = to[1] - from[1];
          const len = Math.hypot(dx, dy) || 1;
          const ux = dx / len;
          const uy = dy / len;
          const off = d / 2;
          const w = this.sz(6);
          const baseX = pos[0] + ux * off;
          const baseY = pos[1] + uy * off;
          p.noStroke();
          p.fill(r, g, b, alpha);
          p.triangle(
            baseX + ux * this.sz(10), baseY + uy * this.sz(10),
            baseX - uy * w, baseY + ux * w,
            baseX + uy * w, baseY - ux * w,
          );
        }
      }
      p.pop();
    }
  }


  // ===============================
  // Board Drawing
  // ===============================

  /**
   * Render the pattern indicators, stations and placed pieces.
   *
   * @param state - Board contents and current pattern.
   * @param layout - Shared station and slot geometry for this board.
   * @returns No value.
   */
  private drawBoard(state: FinityGameState, layout: LayoutData): void {
    // Draw stations
    for (const name of Object.keys(state.board.stations)) {
      const pos = layout.stationPositions[name as StationName];
      if (!pos) continue;
      this.drawStation(name as StationName, name === 'C', pos, layout.stationSize);
    }

    // Draw path pattern indicators (reversed, bottom to top)
    const pattern = [...state.pathPattern].reverse();
    pattern.forEach((cone, ind) => {
      this.p.image(
        cone === 'b' ? this.imgs.ind_side_b : this.imgs.ind_side_w,
        850, 150 + ind * 50, 100, 70,
      );
    });

    // Top indicator on center station
    const centerPos = layout.stationPositions['C'];
    if (centerPos) {
      const topCone = state.pathPattern[state.pathPattern.length - 1];
      this.p.image(
        topCone === 'b' ? this.imgs.ind_top_b : this.imgs.ind_top_w,
        centerPos[0], centerPos[1], this.sz(100), this.sz(100),
      );
    }

    // Draw base posts
    for (const [name, station] of Object.entries(state.board.stations)) {
      if (station.basePost) {
        const pos = layout.stationPositions[name as StationName];
        if (pos) this.drawBasePost(station.basePost, pos);
      }
    }

    // Draw arrows
    for (const slot of state.board.slots) {
      if (slot.contains?.type === 'arrow') {
        this.drawArrowPiece(slot.contains as ArrowState, layout, false);
      }
    }

    // Draw blockers
    for (const slot of state.board.slots) {
      if (slot.contains?.type === 'blocker') {
        this.drawBlockerPiece(slot.contains as BlockerState, layout, false);
      }
    }

    // Draw rings
    for (const [name, station] of Object.entries(state.board.stations)) {
      const pos = layout.stationPositions[name as StationName];
      if (!pos) continue;
      for (const ring of station.rings) {
        if (ring) {
          this.drawRing(ring, pos);
        }
      }
    }
  }

  // ===============================
  // Individual Piece Drawing
  // ===============================

  /**
   * Draw a station sprite with its name.
   *
   * @param name - Station label.
   * @param isCenter - Select the central station image.
   * @param pos - Station center in pixels.
   * @param size - Rendered width and height.
   * @returns No value.
   */
  private drawStation(
    name: StationName, isCenter: boolean,
    pos: [number, number], size: [number, number],
  ): void {
    const img = isCenter ? this.imgs.cs : this.imgs.st;
    this.p.image(img, pos[0], pos[1], ...size);

    // Station label
    this.p.textSize(this.sz(28));
    this.p.textAlign(this.p.CENTER, this.p.CENTER);
    this.p.fill(0, 0, 0, 0.4);
    this.p.text(name, pos[0], pos[1] - this.sz(50));
  }

  /**
   * Select a size-specific sprite and crop the owner's color.
   *
   * @param ring - Ring to draw.
   * @param stationPos - Station center in pixels.
   * @returns No value.
   */
  private drawRing(ring: RingState, stationPos: [number, number]): void {
    const sizeKey = `rings_${ring.size}` as keyof GameImages;
    const img = this.imgs[sizeKey] as p5.Image;
    if (!img) return;

    const crop = COLOR_CROPS[ring.color];
    if (!crop) return;

    this.p.image(img, stationPos[0], stationPos[1], this.sz(100), this.sz(100), ...crop);
  }

  /**
   * Place the owner's base sprite at a station.
   *
   * @param color - Base owner.
   * @param stationPos - Station center in pixels.
   * @returns No value.
   */
  private drawBasePost(color: PlayerColor, stationPos: [number, number]): void {
    const crop = COLOR_CROPS[color];
    if (!crop) return;
    this.p.image(this.imgs.bp, stationPos[0], stationPos[1], this.sz(100), this.sz(100), ...crop);
  }

  /**
   * Orient an arrow on its occupied or prospective slot.
   *
   * @param arrow - Arrow with slot, color and direction.
   * @param layout - Shared station and slot geometry for this board.
   * @param isPreview - Use the preview sprite.
   * @returns No value.
   */
  private drawArrowPiece(arrow: ArrowState, layout: LayoutData, isPreview: boolean): void {
    const slotLayout = layout.slotLayouts[arrow.slotId];
    if (!slotLayout?.midpoint) return;

    const fromPos = layout.stationPositions[arrow.fromStation];
    const toPos = layout.stationPositions[arrow.toStation];
    if (!fromPos || !toPos) return;

    const img = isPreview
      ? (arrow.color === 'b' ? this.imgs.ab_prev : this.imgs.aw_prev)
      : (arrow.color === 'b' ? this.imgs.ab : this.imgs.aw);
    img.resize(Math.round(this.sz(90)), Math.round(this.sz(90)));

    const rise = toPos[1] - fromPos[1];
    const run = toPos[0] - fromPos[0];
    const angle = ROTATIONS[angleLabel(rise, run)] ?? 0;

    const [mx, my] = slotLayout.midpoint;
    this.p.translate(mx, my);
    this.p.rotate(angle);
    this.p.image(img, 0, 0);
    this.p.rotate(-angle);
    this.p.translate(-mx, -my);
  }

  /**
   * Position a colored blocker on its slot.
   *
   * @param blocker - Blocker carrying a color and slot ID.
   * @param layout - Shared station and slot geometry for this board.
   * @param isPreview - Use the preview sprite.
   * @returns No value.
   */
  private drawBlockerPiece(blocker: BlockerState, layout: LayoutData, isPreview: boolean): void {
    const slotLayout = layout.slotLayouts[blocker.slotId];
    if (!slotLayout?.midpoint) return;

    const img = isPreview ? this.imgs.bl_prev : this.imgs.bl;
    const crop = COLOR_CROPS[blocker.color];
    if (!crop) return;

    const angle = ROTATIONS[angleLabel(slotLayout.rise, slotLayout.run)] ?? 0;
    const [mx, my] = slotLayout.midpoint;

    this.p.translate(mx, my);
    this.p.rotate(angle);
    this.p.image(img, 0, 0, this.sz(100), this.sz(100), ...crop);
    this.p.rotate(-angle);
    this.p.translate(-mx, -my);
  }

  // ===============================
  // Move Preview
  // ===============================

  /**
   * Draw a prospective post, arrow or blocker. Ring previews lack a station coordinate.
   *
   * @param piece - Pending piece.
   * @param state - Current position, reserved for contextual previews.
   * @param layout - Shared station and slot geometry for this board.
   * @returns No value.
   */
  private drawMovePreview(piece: GamePiece, state: FinityGameState, layout: LayoutData): void {
    if (piece.type === 'ring') {
      // Ring preview needs a station position — for now skip
      // (requires MovePreview type with station context)
    } else if (piece.type === 'basePost') {
      const pos = layout.stationPositions[piece.toStation];
      if (pos) {
        const crop = COLOR_CROPS[piece.color];
        if (crop) {
          this.p.image(this.imgs.bp_prev, pos[0], pos[1], this.sz(100), this.sz(100), ...crop);
        }
      }
    } else if (piece.type === 'arrow') {
      this.drawArrowPiece(piece as ArrowState, layout, true);
    } else if (piece.type === 'blocker') {
      this.drawBlockerPiece(piece as BlockerState, layout, true);
    }
  }
}

// ===============================
// Helpers
// ===============================

/**
 * Classify the sign of a screen-space displacement.
 *
 * @param rise - Vertical change, positive downward.
 * @param run - Horizontal change, positive rightward.
 * @returns Directional label, defaulting to up for a zero displacement.
 */
function angleLabel(rise: number, run: number): string {
  if (rise > 0) {
    if (run > 0) return 'down_right';
    if (run < 0) return 'down_left';
    return 'down';
  } else if (rise < 0) {
    if (run > 0) return 'up_right';
    if (run < 0) return 'up_left';
    return 'up';
  } else {
    if (run > 0) return 'right';
    if (run < 0) return 'left';
  }
  return 'up';
}
