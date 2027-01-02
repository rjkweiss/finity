/**
 * @file Reject an exact one-turn board undo and the immediate replacement of a removed arrow with
 * the same color.
 */

import type { FinityGameState, MoveAction } from './types';
import { computeZobristHash } from './zobrist';

/**
 * Compute the board key with the turn suppressed
 *
 * @param state - Current game position.
 * @returns Hexadecimal key shared by positions with the same pieces and different active seats.
 */
export const boardHash = (state: FinityGameState): string => {
    return computeZobristHash({ ...state, turnIndex: -1 });
}

/**
 * Screen a pair of actions for overlapping locations.
 *
 * @param candidate - Potential reply.
 * @param last - Previous action.
 * @returns True when they touch a common slot or station and need a board comparison.
 */
const couldBeUndo = (candidate: MoveAction, last: MoveAction): boolean => {

    /**
     * Collect slot IDs touched by one action.
     *
     * @param m - Action whose pieces to inspect.
     * @returns IDs of added or removed slotted pieces, possibly empty or repeated.
     */
    const slots = (m: MoveAction): number[] => {
        const out: number[] = [];
        const a = m.pieceToAdd;
        const r = m.pieceToRemove;
        if (a && (a.type === 'arrow' || a.type === 'blocker')) out.push(a.slotId);
        if (r) out.push(r.slotId);

        return out;
    };

    /**
     * Collect station targets of a ring or base action.
     *
     * @param m - Action whose destinations to inspect.
     * @returns Explicit station and base destination when present.
     */
    const stations = (m: MoveAction): string[] => {
        const out: string[] = [];
        if (m.station) out.push(m.station);
        const a = m.pieceToAdd;
        if (a && a.type === 'basePost') out.push(a.toStation);

        return out;
    };

    const cs = slots(candidate);
    const ls = slots(last);
    if (cs.some((s) => ls.includes(s))) return true;

    const cst = stations(candidate);
    const lst = stations(last);

    return cst.some((s) => lst.includes(s));
}

/**
 * Simulate potentially overlapping replies and exclude exact restorations.
 *
 * @param state - Current position with the preceding board key.
 * @param moves - Candidate replies.
 * @param applyMoveFn - Transition function taking a position and action to its successor.
 * @returns Surviving candidates in order. A simulation error leaves the candidate in the list.
 */
export const filterImmediateUndo = (
    state: FinityGameState,
    moves: MoveAction[],
    applyMoveFn: (s: FinityGameState, m: MoveAction) => FinityGameState,
): MoveAction[] => {
    const prev = state.prevBoardHash;
    if (!prev) return moves; // first move of the game — nothing to undo
    if (state.moveHistory.length === 0) return moves;

    const last = state.moveHistory[state.moveHistory.length - 1].move;

    return moves.filter((move) => {
        if (!couldBeUndo(move, last)) return true;
        try {
            // The exception (rulebook): if the previous move orphaned rings,
            // the board no longer matches `prev`, the hashes differ, and the
            // move is correctly allowed.
            return boardHash(applyMoveFn(state, move)) !== prev;
        } catch {
            // A candidate that will not apply is not an undo - let it through
            return true;
        }
    });
}

/**
 * Check whether the last removal forbids the proposed placement.
 *
 * @param state - Current game position.
 * @param slotId - Proposed slot.
 * @param arrowColor - Color to place.
 * @returns True for the same slot and arrow color in either direction.
 */
export const violatesReplacementRule = (
    state: FinityGameState,
    slotId: number,
    arrowColor: 'b' | 'w',
): boolean => {
    if (state.moveHistory.length === 0) return false;
    const last = state.moveHistory[state.moveHistory.length - 1].move;
    if (last.type !== 'remove') return false;
    const removed = last.pieceToRemove;
    return (
        removed?.type === 'arrow' &&
        removed.color === arrowColor &&
        removed.slotId === slotId
    );
}
