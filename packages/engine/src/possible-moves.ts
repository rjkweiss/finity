/**
 * @file Generate actions in replay order and apply supply, placement, multiplayer and immediate-undo
 * restrictions.
 *
 */

import type {
    FinityGameState,
    PlayerColor,
    StationName,
    MoveAction,
    ArrowColor,
} from './types';

import {
    currentPlayer,
    stationRingCount,
    topmostOpening,
    occupiesHighPoint,
    getAllArrows,
    getAllBlockers,
    canBlockSlot,
    isRedundant,
    applyMove
} from './engine';

import { applyKingmakerRestrictions } from './kingmaker';
import { filterImmediateUndo, violatesReplacementRule } from './no-undo';

import { reachableStations } from './path-analyzer';
import { STATION_SLOTS, SLOT_TO_STATIONS } from './topology';

const ARROW_COLORS: ArrowColor[] = ['b', 'w'];

/** Opponent blockers become removable once there are 20 bridges or more on the board. */
const BLOCKER_REMOVE_MIN_ARROWS = 20;

/** Each player has eight rings of each size (24 in total) */
const RING_SUPPLY_PER_SIZE = 8;

/** thirty-two bridges of each color, shared by all players */
const ARROW_SUPPLY_PER_COLOR = 32;

/**
 * Count an owner's placed rings once per generation pass.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Counts by small, medium and large size.
 */
const ringsOnBoard = (
    state: FinityGameState,
    color: PlayerColor
): Record<'s' | 'm' | 'l', number> => {
    const counts = { s: 0, m: 0, l: 0 };
    for (const station of Object.values(state.board.stations)) {
        for (const ring of station.rings) {
            if (ring && ring.color === color) counts[ring.size]++;
        }
    }
    return counts;
}

/**
 * Count arrows drawn from the shared supply.
 *
 * @param state - Current game position.
 * @returns Black and white counts across all slots.
 */
const arrowsOnBoard = (state: FinityGameState): Record<ArrowColor, number> => {
    const counts = { b: 0, w: 0 };
    for (const slot of state.board.slots) {
        const piece = slot.contains;
        if (piece && piece.type === 'arrow') counts[piece.color]++;
    }
    return counts;
}

// =============================================================
// Public API
// =============================================================

/**
 * Combine piece-specific actions and apply the multiplayer restriction.
 *
 * @param state - Current game position.
 * @param color - Player generating moves. Defaults to the active seat.
 * @returns Ordered candidates before the exact board-undo check.
 */
export const possibleMoves = (
    state: FinityGameState,
    color: PlayerColor = currentPlayer(state),
): MoveAction[] => {
    const trapped = isBasePostTrapped(state, color);
    const generated = [
        ...possibleRingMoves(state, color),
        ...(trapped
            ? possibleTeleportMoves(state, color)
            : possibleBasePostMoves(state, color)
        ),
        ...possibleBlockerMoves(state, color),
        ...possibleBlockerRemoveMoves(state, color),
        ...possibleArrowPlaceMoves(state, color),
        ...possibleArrowReverseMoves(state),
        ...possibleArrowRemoveMoves(state, color),
    ];

    return applyKingmakerRestrictions(
        state,
        color,
        generated
    );
}

/**
 * Exclude actions that immediately restore the preceding board.
 *
 * @param state - Current game position.
 * @param color - Player generating moves. Defaults to the active seat.
 * @returns Ordered legal actions. Saved legal indices depend on this order.
 */
export const legalMoves = (
    state: FinityGameState,
    color: PlayerColor = currentPlayer(state),
): MoveAction[] => {
    return filterImmediateUndo(state, possibleMoves(state, color), applyMove);
};

// =============================================================
// 1. Ring placement
// =============================================================

/**
 * Consider reachable non-center stations other than the player's own base.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Placements in the first free opening that respect the eight-per-size supply.
 */
const possibleRingMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];
    const reachable = reachableStations(state, color);
    const supply = ringsOnBoard(state, color);

    for (const name of reachable) {
        if (name === 'C') continue;
        const station = state.board.stations[name as StationName];
        if (!station) continue;
        if (stationRingCount(station) >= 3) continue;
        if (station.basePost === color) continue;

        const size = topmostOpening(station);
        if (!size) continue;

        // supply cap: a ring can only be placed if one of that size is left in hand
        if (supply[size] >= RING_SUPPLY_PER_SIZE) continue;

        moves.push({
            type: 'place',
            pieceToAdd: { type: 'ring', color, size },
            station: name as StationName,
        });
    }

    return moves;
}

// =============================================================
// 2. Base-post move
// =============================================================

/**
 * Enumerate ordinary relocations for a mobile base.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Base replacements whose new path reaches an owned ring.
 */
const possibleBasePostMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];

    for (const name of Object.keys(state.board.stations) as StationName[]) {
        if (!canMoveBasePost(state, name, color)) continue;
        moves.push({
            type: 'replace',
            pieceToAdd: { type: 'basePost', color, toStation: name },
        });
    }

    return moves;
}

/**
 * Test a non-center destination for a free base slot and access to an owned ring.
 *
 * @param state - Current game position.
 * @param name - Candidate station.
 * @param color - Owner of the moving base.
 * @returns True if ordinary relocation is allowed.
 */
const canMoveBasePost = (
    state: FinityGameState,
    name: StationName,
    color: PlayerColor
): boolean => {
    const station = state.board.stations[name];
    if (!station) return false;
    if (station.basePost) return false;   // destination must have no base post
    if (name === 'C') return false;        // never the center

    return newPathHasRings(state, name, color);
}

// =============================================================
// Teleport
// =============================================================

/**
 * Inspect the active neighbors of the base, excluding the center.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns True if at least one neighbor exists and all are full of opposing rings.
 */
export const isBasePostTrapped = (
    state: FinityGameState,
    color: PlayerColor
): boolean => {
    const base = (Object.keys(state.board.stations) as StationName[])
        .find((n) => state.board.stations[n]?.basePost === color);
    if (!base) return false;

    const neighbors = (Object.keys(STATION_SLOTS[base] ?? {}) as StationName[])
        .filter((n) => n!== 'C' && state.board.stations[n]);

    if (neighbors.length === 0) return false;

    return neighbors.every((n) => {
        const st = state.board.stations[n]!;
        if (stationRingCount(st) < 3) return false;
        return st.rings.every((r) => r === null || r.color !== color);
    });

};

/**
 * Enumerate escape destinations for an already trapped base.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Replacements at non-center stations without a base or rings.
 */
const possibleTeleportMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];

    for (const name of Object.keys(state.board.stations) as StationName[]) {
        if (name === 'C') continue;
        const st = state.board.stations[name];
        if (!st) continue;
        if (st.basePost) continue;
        if (stationRingCount(st) > 0) continue;

        moves.push({
            type: 'replace',
            pieceToAdd: { type: 'basePost', color, toStation: name },
        });
    }

    return moves;
};

/**
 * Check a prospective start and its reachable stations for an owned ring.
 *
 * @param state - Current game position.
 * @param fromStation - Proposed new base station.
 * @param color - Player whose rings count.
 * @returns True when at least one such ring is reachable.
 */
const newPathHasRings = (
    state: FinityGameState,
    fromStation: StationName,
    color: PlayerColor
): boolean => {
    const reachable = reachableStations(state, color, fromStation);
    for (const name of reachable) {
        const st = state.board.stations[name as StationName];
        if (st && st.rings.some(r => r !== null && r.color === color)) return true;
    }

    return false;
}

// =============================================================
// 3. Blocker relocate
// =============================================================

/**
 * Pair each own blocker with an empty active slot that passes the opening rule.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Relocations including empty slots affected by arrow interference.
 */
const possibleBlockerMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];
    const ownBlockers = getAllBlockers(state).filter(b => b.color === color);
    if (ownBlockers.length === 0) return moves;

    for (const slot of state.board.slots) {
        if (slot.contains !== null) continue;                 // (no blocked check — intentional)
        if (!stationsActive(state, slot.id)) continue;
        if (!canBlockSlot(state, slot.id, color, 'blocker')) continue;

        for (const old of ownBlockers) {
            moves.push({
                type: 'replace',
                pieceToRemove: old,
                pieceToAdd: { type: 'blocker', color, slotId: slot.id },
            });
        }
    }

    return moves;
}

// =============================================================
// 4. Blocker remove (opponents only, late game)
// =============================================================

/**
 * Check the shared arrow count before allowing opposing blocker removal.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Removal actions for opposing blockers once at least 20 arrows are on the board.
 */
const possibleBlockerRemoveMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];
    if (getAllArrows(state).length < BLOCKER_REMOVE_MIN_ARROWS) return moves;

    for (const blocker of getAllBlockers(state)) {
        if (blocker.color !== color) {
            moves.push({ type: 'remove', pieceToRemove: blocker });
        }
    }

    return moves;
}

// =============================================================
// 5. Arrow place
// =============================================================

/**
 * Enumerate available directions and colors subject to interference, stock and replacement limits.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Nonredundant arrow placements satisfying the opening rule.
 */
const possibleArrowPlaceMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];

    // Hoisted: arrowsOnBoard scans all 72 slots and supply cannot change within a single generation pass
    const onBoard = arrowsOnBoard(state);
    const exhausted: Record<ArrowColor, boolean> = {
        b: onBoard.b >= ARROW_SUPPLY_PER_COLOR,
        w: onBoard.w >= ARROW_SUPPLY_PER_COLOR,
    };

    if (exhausted.b && exhausted.w) return moves;

    for (const fromName of Object.keys(state.board.stations) as StationName[]) {
        const fromSlots = STATION_SLOTS[fromName];
        if (!fromSlots) continue;

        for (const toName of Object.keys(fromSlots) as StationName[]) {
            if (!(toName in state.board.stations)) continue;
            const channels = fromSlots[toName] as Record<string, number>;

            for (const channel of Object.keys(channels)) {
                const slotId = channels[channel];
                const slot = state.board.slots[slotId];
                if (slot.contains !== null || slot.blocked) continue;
                if (!canBlockSlot(state, slotId, color, 'arrow')) continue;

                for (const arrowColor of ARROW_COLORS) {
                    if (exhausted[arrowColor]) continue;
                    if (isRedundant(state, slotId, toName, arrowColor)) continue;
                    if (violatesReplacementRule(state, slotId, arrowColor)) continue;

                    moves.push({
                        type: 'place',
                        pieceToAdd: {
                            type: 'arrow',
                            color: arrowColor,
                            fromStation: fromName,
                            toStation: toName,
                            slotId,
                        },
                    });
                }
            }
        }
    }

    return moves;
}

// =============================================================
// 6. Arrow reverse
// =============================================================

/**
 * Swap each arrow's endpoints while preserving its slot and color.
 *
 * @param state - Current game position.
 * @returns Reversals that would not duplicate a parallel arrow.
 */
const possibleArrowReverseMoves = (state: FinityGameState): MoveAction[] => {
    const moves: MoveAction[] = [];

    for (const arrow of getAllArrows(state)) {
        if (isRedundant(state, arrow.slotId, arrow.fromStation, arrow.color)) continue;

        moves.push({
            type: 'replace',
            pieceToRemove: arrow,
            pieceToAdd: {
                type: 'arrow',
                color: arrow.color,
                fromStation: arrow.toStation,
                toStation: arrow.fromStation,
                slotId: arrow.slotId,
            },
        });
    }

    return moves;
}

// =============================================================
// 7. Arrow remove
// =============================================================

/**
 * Find incoming arrows at controlled high points outside the center.
 *
 * @param state - Current game position.
 * @param color - Player generating the action.
 * @returns Removal actions for eligible arrows.
 */
const possibleArrowRemoveMoves = (
    state: FinityGameState,
    color: PlayerColor
): MoveAction[] => {
    const moves: MoveAction[] = [];

    for (const stationName of Object.keys(state.board.stations) as StationName[]) {
        if (!occupiesHighPoint(state, color, stationName)) continue;

        const slots = STATION_SLOTS[stationName];
        if (!slots) continue;

        for (const toName of Object.keys(slots) as StationName[]) {
            const channels = slots[toName] as Record<string, number>;
            for (const channel of Object.keys(channels)) {
                const slotId = channels[channel];
                const piece = state.board.slots[slotId].contains;
                if (
                    piece && piece.type === 'arrow' && piece.toStation === stationName
                ) {
                    // A bridge leading to the center station cannot be removed in one move
                    // it can be reversed and then removed later
                    if (piece.toStation === 'C') continue;
                    moves.push({ type: 'remove', pieceToRemove: piece });
                }
            }
        }
    }

    return moves;
}

// =============================================================
// Internal
// =============================================================

/**
 * Check the topology of a candidate slot.
 *
 * @param state - Current game position.
 * @param slotId - Slot whose station pair to test.
 * @returns True if both endpoint stations exist on the current board.
 */
const stationsActive = (state: FinityGameState, slotId: number): boolean => {
    const pair = SLOT_TO_STATIONS[slotId];
    if (!pair) return false;
    return pair[0] in state.board.stations && pair[1] in state.board.stations;
}
