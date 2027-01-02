/**
 * @file Resolve pointer coordinates against currently selectable board targets using the renderer's
 * layout.
 */

import type { BoardTarget } from './moveInputHandler';
import type { LayoutData } from './layout';

/**
 * Look up a station center or slot midpoint.
 *
 * @param target - Station or slot to locate.
 * @param layout - Shared station and slot geometry for this board.
 * @returns Pixel coordinates, or null if the target is absent from this layout.
 */
export function targetPixel(target: BoardTarget, layout: LayoutData): [number, number] | null {
    if (target.kind === 'station') {
        return layout.stationPositions[target.station] ?? null;
    }
    return layout.slotLayouts[target.slotId]?.midpoint ?? null;
}

/**
 * Snap a pointer to the nearest visible candidate within a circular radius.
 *
 * @param x - Horizontal position in board pixels.
 * @param y - Vertical position in board pixels.
 * @param candidates - Currently selectable stations and slots.
 * @param layout - Shared station and slot geometry for this board.
 * @param maxDist - Inclusive maximum distance in pixels.
 * @returns Closest eligible target, preferring the later one on ties, or null.
 */
export function nearestTarget(
    x: number,
    y: number,
    candidates: readonly BoardTarget[],
    layout: LayoutData,
    maxDist: number,
): BoardTarget | null {
    let best: BoardTarget | null = null;
    let bestD2 = maxDist * maxDist;
    for (const t of candidates) {
        const p = targetPixel(t, layout);
        if (!p) continue;
        const dx = p[0] - x;
        const dy = p[1] - y;
        const d2 = dx * dx + dy * dy;
        if (d2 <= bestD2) {
            bestD2 = d2;
            best = t;
        }
    }
    return best;
}
