/**
 * @file Map engine observations and legal moves to the versioned flat representation shared by the
 * two-player RL tools.
 *
 * Only active stations and slots occupy the flat layout. Resolve an ID through the current legal
 * map. The observation encodes the board from the learner’s perspective.
 */

import type { FinityGameState, MoveAction, PlayerColor, StationName } from '@finity/engine';
import { DRAW_ROUND_LIMIT, legalMoves, SLOT_TO_STATIONS, STATIONS_BY_PLAYER_COUNT } from '@finity/engine';

export const ENCODING_VERSION = 1;
// =============================================================
// Layout
// =============================================================

/** Canonical station order = the numeric ids in the redesign summary (C=0, inner ring 1-6, outer 7-12). */
const STATION_ORDER: StationName[] = ['C', 'N', 'NE', 'SE', 'S', 'SW', 'NW', 'FNW', 'FNE', 'E', 'FSE', 'FSW', 'W'];

const STATION_FEATURES = 8; // 3 stack layers x (mine, theirs) + base post (mine, theirs)
const SLOT_FEATURES = 7;    // arrow: black fwd/bwd, white fwd/bwd; blocker mine/theirs; blocked
const GLOBAL_FEATURES = 23;

const RING_SUPPLY_PER_SIZE = 8;
const ARROW_SUPPLY_PER_COLOR = 32;
const BLOCKER_REMOVE_MIN_ARROWS = 20;
const MAX_RINGS = RING_SUPPLY_PER_SIZE * 3;
/** Each player starts with two blockers and can only lose them, so rank is 0 or 1. */
const BLOCKERS_PER_PLAYER = 2;

export interface BoardLayout {
    readonly boardSize: 2 | 3 | 4;
    /** Active stations in canonical order. */
    readonly stations: readonly StationName[];
    /** Active slot ids, ascending. */
    readonly slots: readonly number[];
    readonly stationIndex: Readonly<Record<string, number>>;
    readonly slotIndex: ReadonlyMap<number, number>;
    /** Stations a ring or base post can be placed on (everything but the centre). */
    readonly placeable: readonly StationName[];
    readonly placeableIndex: Readonly<Record<string, number>>;
    readonly obsDim: number;
    readonly actionCount: number;
    /** Start of each action block in the flat action index. */
    readonly offsets: Readonly<Record<'ring' | 'basePost' | 'arrow' | 'reverse' | 'arrowRemove' | 'blockerRemove' | 'blockerMove', number>>;
}

const LAYOUTS = new Map<number, BoardLayout>();

/**
 * Build a stable feature and action index space from the active topology.
 *
 * @param boardSize - Initial board size. The learned player uses size two.
 * @returns Station and slot maps, block offsets and observation and action dimensions.
 */
export function makeLayout(boardSize: 2 | 3 | 4): BoardLayout {
    const cached = LAYOUTS.get(boardSize);
    if (cached) return cached;

    const active = new Set<StationName>(STATIONS_BY_PLAYER_COUNT[boardSize]);
    const stations = STATION_ORDER.filter((s) => active.has(s));
    const slots: number[] = [];
    SLOT_TO_STATIONS.forEach(([a, b], id) => {
        if (active.has(a) && active.has(b)) slots.push(id);
    });

    const stationIndex: Record<string, number> = {};
    stations.forEach((s, i) => { stationIndex[s] = i; });
    const slotIndex = new Map<number, number>();
    slots.forEach((id, i) => slotIndex.set(id, i));
    const placeable = stations.filter((s) => s !== 'C');
    const placeableIndex: Record<string, number> = {};
    placeable.forEach((s, i) => { placeableIndex[s] = i; });

    const n = slots.length;
    const offsets = {
        ring: 0,
        basePost: placeable.length,
        arrow: 2 * placeable.length,
        reverse: 2 * placeable.length + 4 * n,
        arrowRemove: 2 * placeable.length + 5 * n,
        blockerRemove: 2 * placeable.length + 6 * n,
        blockerMove: 2 * placeable.length + 7 * n,
    } as const;

    const layout: BoardLayout = {
        boardSize,
        stations,
        slots,
        stationIndex,
        slotIndex,
        placeable,
        placeableIndex,
        obsDim: stations.length * STATION_FEATURES + n * SLOT_FEATURES + GLOBAL_FEATURES,
        actionCount: offsets.blockerMove + BLOCKERS_PER_PLAYER * n,
        offsets,
    };
    LAYOUTS.set(boardSize, layout);
    return layout;
}

/**
 * Describe each input block and the matching action offsets.
 *
 * @param layout - Layout for the chosen topology.
 * @returns Feature names, offsets, counts and block dimensions for external consumers.
 */
export function describeObservation(layout: BoardLayout) {
    const stationsLen = layout.stations.length * STATION_FEATURES;
    const slotsLen = layout.slots.length * SLOT_FEATURES;
    return {
        obsDim: layout.obsDim,
        actionCount: layout.actionCount,
        stations: { offset: 0, count: layout.stations.length, features: STATION_FEATURES, names: layout.stations },
        slots: { offset: stationsLen, count: layout.slots.length, features: SLOT_FEATURES, ids: layout.slots },
        globals: { offset: stationsLen + slotsLen, features: GLOBAL_FEATURES },
        // layer = position in the ring stack, 0 on top. On placed rings layer equals size (small, medium, large).
        stationFeatureNames: ['layer0_mine', 'layer0_theirs', 'layer1_mine', 'layer1_theirs', 'layer2_mine', 'layer2_theirs', 'basepost_mine', 'basepost_theirs'],
        slotFeatureNames: ['arrow_black_fwd', 'arrow_black_bwd', 'arrow_white_fwd', 'arrow_white_bwd', 'blocker_mine', 'blocker_theirs', 'blocked'],
        globalFeatureNames: [
            ...Array.from({ length: 8 }, (_, i) => `pattern_${i}_black`),
            'first_seat', 'draw_clock', 'ply_fraction', 'arrows_black', 'arrows_white', 'blocker_removal_open',
            'rings_mine', 'rings_theirs',
            'supply_mine_small', 'supply_mine_medium', 'supply_mine_large',
            'supply_theirs_small', 'supply_theirs_medium', 'supply_theirs_large',
            'max_position_repeat',
        ],
        actionBlocks: layout.offsets,
    };
}

// =============================================================
// Observation
// =============================================================

export interface ObservationOptions {
    /** Move cap of the episode; only used to scale the ply counter. */
    maxMoves: number;
}

/**
 * Encode board occupancy, supplies, draw counters and pattern from one seat's perspective.
 *
 * @param state - Current game position.
 * @param me - Owner interpreted as the learner.
 * @param layout - Layout matching this board.
 * @param opts - Positive maximum game length used to scale the ply feature.
 * @returns A new float vector in the layout's feature order.
 */
export function encodeObservation(
    state: FinityGameState,
    me: PlayerColor,
    layout: BoardLayout,
    opts: ObservationOptions,
): Float32Array {
    const out = new Float32Array(layout.obsDim);
    let o = 0;

    // --- stations: who holds each ring slot, who owns the base post ---
    const rings: Record<'mine' | 'theirs', [number, number, number]> = { mine: [0, 0, 0], theirs: [0, 0, 0] };
    let myRings = 0;
    let theirRings = 0;
    for (const name of layout.stations) {
        const st = state.board.stations[name];
        for (let layer = 0; layer < 3; layer++) {
            const r = st.rings[layer];
            if (!r) continue;
            const mine = r.color === me;
            out[o + layer * 2 + (mine ? 0 : 1)] = 1;
            // Supply is counted by the ring's own size, exactly as legalMoves does: the
            // centre stack holds large rings in layers 0 and 1, so layer != size there.
            rings[mine ? 'mine' : 'theirs'][r.size === 's' ? 0 : r.size === 'm' ? 1 : 2]++;
            if (mine) myRings++; else theirRings++;
        }
        if (st.basePost) out[o + 6 + (st.basePost === me ? 0 : 1)] = 1;
        o += STATION_FEATURES;
    }

    // --- slots: arrow colour+direction, blocker owner, blocked flag ---
    let black = 0;
    let white = 0;
    for (const id of layout.slots) {
        const slot = state.board.slots[id];
        const c = slot.contains;
        if (c?.type === 'arrow') {
            const forward = c.fromStation === SLOT_TO_STATIONS[id][0];
            out[o + (c.color === 'b' ? 0 : 2) + (forward ? 0 : 1)] = 1;
            if (c.color === 'b') black++; else white++;
        } else if (c?.type === 'blocker') {
            out[o + 4 + (c.color === me ? 0 : 1)] = 1;
        }
        if (slot.blocked) out[o + 6] = 1;
        o += SLOT_FEATURES;
    }

    // --- globals ---
    for (let i = 0; i < 8; i++) out[o + i] = state.pathPattern[i] === 'b' ? 1 : 0;
    const players = state.config.playerColors.length;
    out[o + 8] = state.config.playerColors[0] === me ? 1 : 0;
    out[o + 9] = Math.min(1, state.turnsSinceRingChange / (DRAW_ROUND_LIMIT * players));
    out[o + 10] = Math.min(1, state.moveHistory.length / opts.maxMoves);
    out[o + 11] = black / ARROW_SUPPLY_PER_COLOR;
    out[o + 12] = white / ARROW_SUPPLY_PER_COLOR;
    out[o + 13] = black + white >= BLOCKER_REMOVE_MIN_ARROWS ? 1 : 0;
    out[o + 14] = myRings / MAX_RINGS;
    out[o + 15] = theirRings / MAX_RINGS;
    for (let s = 0; s < 3; s++) {
        out[o + 16 + s] = (RING_SUPPLY_PER_SIZE - rings.mine[s]) / RING_SUPPLY_PER_SIZE;
        out[o + 19 + s] = (RING_SUPPLY_PER_SIZE - rings.theirs[s]) / RING_SUPPLY_PER_SIZE;
    }
    // Most-repeated position so far: 0 = none repeated, 1 = one position seen twice
    // (the third occurrence voids the game). A deliberately cheap proxy: it warns
    // that repetition is close but cannot say which move would cause it.
    let maxRepeat = 1;
    for (const n of Object.values(state.positionCounts ?? {})) if (n > maxRepeat) maxRepeat = n;
    out[o + 22] = Math.min(1, (maxRepeat - 1) / 2);

    return out;
}

// =============================================================
// Actions
// =============================================================

/**
 * Convert a candidate action to its flat policy ID.
 *
 * @param layout - Action blocks for the current board.
 * @param state - Pre-move state used to order the player's blockers.
 * @param color - Acting player.
 * @param move - Candidate engine action.
 * @returns Action ID for this state and seat.
 * @throws If a piece, station, slot or source blocker cannot be represented.
 */
export function encodeMove(
    layout: BoardLayout,
    state: FinityGameState,
    color: PlayerColor,
    move: MoveAction,
): number {
    const { offsets, slotIndex, placeableIndex } = layout;

    /**
     * Convert a physical slot to a compact feature index.
     *
     * @param id - Physical slot ID.
     * @returns Zero-based position among active slots.
     * @throws If the slot is absent from this board.
     */
    const slotAt = (id: number): number => {
        const i = slotIndex.get(id);
        if (i === undefined) throw new Error(`slot ${id} is not on the ${layout.boardSize}-player board`);
        return i;
    };
    const add = move.pieceToAdd;
    const rem = move.pieceToRemove;
    const n = layout.slots.length;

    if (move.type === 'remove') {
        if (rem?.type === 'arrow') return offsets.arrowRemove + slotAt(rem.slotId);
        if (rem?.type === 'blocker') return offsets.blockerRemove + slotAt(rem.slotId);
        throw new Error(`unencodable remove move: ${JSON.stringify(move)}`);
    }
    if (!add) throw new Error(`move has nothing to add: ${JSON.stringify(move)}`);

    switch (add.type) {
        case 'ring': {
            const i = placeableIndex[move.station as string];
            if (i === undefined) throw new Error(`ring on unplaceable station ${move.station}`);
            return offsets.ring + i;
        }
        case 'basePost': {
            const i = placeableIndex[add.toStation];
            if (i === undefined) throw new Error(`base post to unplaceable station ${add.toStation}`);
            return offsets.basePost + i;
        }
        case 'arrow': {
            const s = slotAt(add.slotId);
            if (move.type === 'replace') return offsets.reverse + s;
            const forward = add.fromStation === SLOT_TO_STATIONS[add.slotId][0];
            return offsets.arrow + s * 4 + (add.color === 'b' ? 0 : 2) + (forward ? 0 : 1);
        }
        case 'blocker': {
            if (!rem) throw new Error('blocker move without a source blocker');
            const own: number[] = [];
            for (const sl of state.board.slots) {
                if (sl.contains?.type === 'blocker' && sl.contains.color === color) own.push(sl.id);
            }
            own.sort((a, b) => a - b);
            const rank = own.indexOf(rem.slotId);
            if (rank < 0 || rank >= BLOCKERS_PER_PLAYER) throw new Error(`blocker rank ${rank} out of range`);
            return offsets.blockerMove + rank * n + slotAt(add.slotId);
        }
    }
}

export interface LegalActions {
    /** Ascending action indices that are legal now. */
    indices: number[];
    /** The exact engine move for each legal index. */
    byIndex: Map<number, MoveAction>;
}

/**
 * Encode every legal action and reject collisions.
 *
 * @param layout - Layout matching the current board.
 * @param state - Current game position.
 * @param color - Player whose action mask to build.
 * @returns Sorted action IDs and a map from each ID to its engine move.
 * @throws If an ID is outside the layout or represents two moves.
 */
export function legalActions(layout: BoardLayout, state: FinityGameState, color: PlayerColor): LegalActions {
    const byIndex = new Map<number, MoveAction>();
    for (const move of legalMoves(state, color)) {
        const idx = encodeMove(layout, state, color, move);
        if (idx < 0 || idx >= layout.actionCount) throw new Error(`action index ${idx} outside [0, ${layout.actionCount})`);
        const clash = byIndex.get(idx);
        if (clash) {
            throw new Error(`two legal moves share action index ${idx}: ${JSON.stringify(clash)} and ${JSON.stringify(move)}`);
        }
        byIndex.set(idx, move);
    }
    return { indices: [...byIndex.keys()].sort((a, b) => a - b), byIndex };
}
