/**
 * @file Navigate a read-only prefix of recorded play while keeping the running game's state intact.
 */

import { applyMove, type FinityGameState, type RecordedMove } from '@finity/engine';

/**
 * What the board is showing.
 *   null — the live game (follows new moves as they happen)
 *   k    — the position after the first k moves; 0 is the starting position
 */
export type ViewIndex = number | null;

export type HistoryAction = 'back' | 'forward' | 'live';

/**
 * Move the view within available history and follow live play upon reaching the newest state.
 *
 * @param view - Displayed count, or null if live.
 * @param totalMoves - Number of moves played so far.
 * @param action - Navigation command.
 * @param firstIndex - Move count already present at restore time, default zero.
 * @returns Historical move count, or null for the live position.
 */
export function navigateHistory(
    view: ViewIndex,
    totalMoves: number,
    action: HistoryAction,
    firstIndex = 0,
): ViewIndex {
    switch (action) {
        case 'live':
            return null;
        case 'back': {
            const from = view ?? totalMoves;
            const to = Math.max(firstIndex, from - 1);
            return to >= totalMoves ? null : to;
        }
        case 'forward': {
            if (view === null) return null;
            const to = view + 1;
            return to >= totalMoves ? null : to;
        }
    }
}

/**
 * Apply a history prefix above the initial state's existing move count.
 *
 * @param initial - Starting or restored position.
 * @param moves - Complete move history including any restored prefix.
 * @param k - Requested number of applied moves.
 * @returns Rebuilt position capped at the available moves. Reapplied actions receive fresh
 *   timestamps.
 */
export function positionAt(
    initial: FinityGameState,
    moves: readonly RecordedMove[],
    k: number,
): FinityGameState {
    let s = initial;
    for (let i = initial.moveHistory.length; i < k && i < moves.length; i++) {
        s = applyMove(s, moves[i].move);
    }

    return s;
}

/**
 * Explain which historical board is on screen.
 *
 * @param view - Viewed move count, or null if live.
 * @param totalMoves - Current game length in moves.
 * @returns Status message or null for live play.
 */
export function historyLabel(view: ViewIndex, totalMoves: number): string | null {
    if (view === null) return null;
    const where = view === 0 ? 'the starting position' : `the position after move ${view}`;

    return `Viewing ${where} of ${totalMoves}. Press ⏭ to return to the live game.`;
}
