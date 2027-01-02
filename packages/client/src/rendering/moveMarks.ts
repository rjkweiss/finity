/**
 * @file Derive renderer-independent annotations for the displayed board's last move and the hovered
 * log entry.
 */

import type { MoveAction, StationName } from '@finity/engine';
import { primaryTarget, type BoardTarget } from './moveInputHandler';

export type MarkStyle = 'last' | 'hover';

export interface MoveMark {
    readonly style: MarkStyle;
    /** Where the move landed: the slot or station it placed or changed. */
    readonly target: BoardTarget;
    /** Arrow placements and reversals: the direction the arrow now points. */
    readonly direction?: { readonly from: StationName; readonly to: StationName };
    /** A blocker that moved between slots: the slot it left. */
    readonly origin?: BoardTarget;
    /** The move took a piece off the board, so nothing is left to see there. */
    readonly removal: boolean;
}

/**
 * Extract the target and any movement direction, source or removal cue.
 *
 * @param move - Action to annotate.
 * @param style - Last-move or hover treatment.
 * @returns Move mark or null when there is no useful target.
 */
export function markForMove(move: MoveAction, style: MarkStyle): MoveMark | null {
    const target = primaryTarget(move);
    if (!target) return null;

    const add = move.pieceToAdd;
    const removed = move.pieceToRemove;

    const direction =
        add?.type === 'arrow' ? { from: add.fromStation, to: add.toStation } : undefined;

    const origin =
        add?.type === 'blocker' && removed?.type === 'blocker' && removed.slotId !== add.slotId
            ? ({ kind: 'slot', slotId: removed.slotId } as const)
            : undefined;

    return {
        style,
        target,
        ...(direction ? { direction } : {}),
        ...(origin ? { origin } : {}),
        removal: move.type === 'remove',
    };
}

/**
 * Build annotations with hover taking precedence for identical actions.
 *
 * @param lastMove - Action producing the displayed board, if any.
 * @param hovered - Action under the pointer in the log, if any.
 * @returns Zero to two marks in draw order.
 */
export function boardMarks(
    lastMove: MoveAction | null | undefined,
    hovered: MoveAction | null | undefined,
): MoveMark[] {
    const marks: MoveMark[] = [];
    const sameMove = !!lastMove && !!hovered && JSON.stringify(lastMove) === JSON.stringify(hovered);

    if (lastMove && !sameMove) {
        const m = markForMove(lastMove, 'last');
        if (m) marks.push(m);
    }
    if (hovered) {
        const m = markForMove(hovered, 'hover');
        if (m) marks.push(m);
    }

    return marks;
}
