/**
 * @file Limit arrow changes and blocker placement by trailing players when at least three seats
 * remain active.
 *
 * When two other players are more than two crossings ahead, the affected placements and reversals
 * must touch a station marked by the player.
 */

import type { FinityGameState, MoveAction, PlayerColor, StationName } from './types';
import { SLOT_TO_STATIONS } from './topology';
import { longestPathCrossings } from './path-analyzer';

/** Gap, in crossings, beyond which a player counts as "behind" */
export const KINGMAKER_GAP = 2;

/** How many opponents must be ahead by more than KINGMAKER_GAP. */
export const KINGMAKER_MIN_LEADERS = 2;

/**
 * Compare supported path lengths of the remaining players.
 *
 * @param state - Current game position.
 * @param color - Player subject to the restriction check.
 * @returns True if at least three are active and two leaders exceed this player by more than two
 *   crossings.
 */
export const isKingmakerRestricted = (
    state: FinityGameState,
    color: PlayerColor,
): boolean => {
    // Apply restrictions only while at least three players remain active.
    const players = state.config.playerColors.filter(
        (c) => !state.winners.includes(c) && !state.defaulted.includes(c)
    );
    if (players.length < 3) return false;

    const mine = longestPathCrossings(state, color);

    let leaders = 0;
    for (const other of players) {
        if (other === color) continue;
        if (longestPathCrossings(state, other) - mine > KINGMAKER_GAP) leaders++;
        if (leaders >= KINGMAKER_MIN_LEADERS) return true;
    }

    return false;
}

/**
 * Collect all slots touching a player's base or rings.
 *
 * @param state - Current game position.
 * @param color - Player subject to the restriction check.
 * @returns Slot IDs adjacent to at least one owned marker.
 */
export const kingmakerAllowedSlots = (
    state: FinityGameState,
    color: PlayerColor,
): Set<number> => {
    const marked = new Set<StationName>();
    for (const [name, station] of Object.entries(state.board.stations)) {
        if (station.basePost === color) {
            marked.add(name as StationName);
            continue;
        }
        if (station.rings.some((r) => r !== null && r.color === color)) {
            marked.add(name as StationName);
        }
    }

    const allowed = new Set<number>();
    for (let slotId = 0; slotId < SLOT_TO_STATIONS.length; slotId++) {
        const pair = SLOT_TO_STATIONS[slotId];
        if (!pair) continue;
        if (marked.has(pair[0]) || marked.has(pair[1])) allowed.add(slotId);
    }
    return allowed;
}

/**
 * Classify the action by the piece being added.
 *
 * @param move - Candidate move to classify.
 * @returns True for an arrow placement, reversal or blocker relocation.
 */
const isRestrictableMove = (move: MoveAction): boolean => {
    const add = move.pieceToAdd;
    if (!add) return false;
    return add.type === 'arrow' || add.type === 'blocker';
}

/**
 * Locate the slot affected by a restricted placement.
 *
 * @param move - Candidate action to inspect.
 * @returns Destination slot ID, or null when the restriction does not apply.
 */
const targetSlot = (move: MoveAction): number | null => {
    const add = move.pieceToAdd;
    if (add && (add.type === 'arrow' || add.type === 'blocker')) return add.slotId;
    return null;
}

/**
 * Limit affected placements to slots touching an owned marker.
 *
 * @param state - Current game position.
 * @param color - Player subject to the restriction check.
 * @param moves - Generated actions before this rule is applied.
 * @returns Filtered actions in original order, or the input list for an unrestricted player.
 */
export const applyKingmakerRestrictions = (
    state: FinityGameState,
    color: PlayerColor,
    moves: MoveAction[],
): MoveAction[] => {
    if (!isKingmakerRestricted(state, color)) return moves;

    const allowed = kingmakerAllowedSlots(state, color);
    return moves.filter((move) => {
        if (!isRestrictableMove(move)) return true;
        const slot = targetSlot(move);
        return slot === null || allowed.has(slot);
    });
}
