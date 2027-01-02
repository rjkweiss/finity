/**
 * @file Compute stable game-position keys for board comparison and search, including the active seat
 * when valid.
 *
 * Keep the key order stable across runs. The table contains 288 arrow, 156 ring, 288 blocker, 52
 * base and four side-to-move keys. Stored hashes are hexadecimal strings.
 */

import type { FinityGameState, PlayerColor, ArrowColor } from './types';
import { NAME_TO_NUMBER, SLOT_TO_STATIONS } from './topology';

// -------------------------------------------------------------------------
// Fixed feature ordering
// -------------------------------------------------------------------------

/** Canonical player-color order for indexing. Covers every possible color. */
const COLORS: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];
const N_STATIONS = 13; // numeric ids 0..12
const N_SLOTS = 72;

const ARROWS = N_SLOTS * 2 * 2; // 288
const RINGS = N_STATIONS * 4 * 3; // 156
const BLOCKERS = N_SLOTS * 4; // 288
const BASEPOSTS = N_STATIONS * 4; // 52
const SIDES = 4;

const OFF_ARROWS = 0;
const OFF_RINGS = OFF_ARROWS + ARROWS; // 288
const OFF_BLOCKERS = OFF_RINGS + RINGS; // 444
const OFF_BASEPOSTS = OFF_BLOCKERS + BLOCKERS; // 732
const OFF_SIDES = OFF_BASEPOSTS + BASEPOSTS; // 784
const TABLE_SIZE = OFF_SIDES + SIDES; // 788

const MASK64 = (1n << 64n) - 1n;

// -------------------------------------------------------------------------
// Deterministic key table (splitmix64 from a fixed seed)
// -------------------------------------------------------------------------

/**
 * Generate deterministic 64-bit feature keys.
 *
 * @param seed - Initial generator state.
 * @param n - Number of keys to allocate.
 * @returns Keys in the feature layout's index order.
 */
function makeKeyTable(seed: bigint, n: number): bigint[] {
    let x = seed & MASK64;
    const out = new Array<bigint>(n);
    for (let i = 0; i < n; i++) {
        // splitmix64
        x = (x + 0x9e3779b97f4a7c15n) & MASK64;
        let z = x;
        z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
        z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
        z = z ^ (z >> 31n);
        out[i] = z & MASK64;
    }
    return out;
}

const KEYS: bigint[] = makeKeyTable(0x00c0ffee_1decade5n, TABLE_SIZE);

// -------------------------------------------------------------------------
// Index helpers
// -------------------------------------------------------------------------

/**
 * Map an owner to its fixed feature index.
 *
 * @param c - Player color to locate.
 * @returns Zero-based color index, or −1 for an unknown color.
 */
function colorIndex(c: PlayerColor): number {
    return COLORS.indexOf(c);
}

/**
 * Select the key for a directed arrow.
 *
 * @param slotId - Occupied slot ID.
 * @param color - Black or white arrow color.
 * @param dir - Zero for the stored endpoint order, one for the reverse.
 * @returns Feature key for this slot, arrow color and orientation.
 */
function arrowKey(slotId: number, color: ArrowColor, dir: 0 | 1): bigint {
    const colorBit = color === 'b' ? 0 : 1;
    return KEYS[OFF_ARROWS + slotId * 4 + colorBit * 2 + dir];
}

/**
 * Select the key for one ring opening.
 *
 * @param stationIdx - Numeric station index.
 * @param colorIdx - Owner's color index.
 * @param sizeIdx - Opening index from small to large.
 * @returns Feature key for this location and owner.
 */
function ringKey(stationIdx: number, colorIdx: number, sizeIdx: number): bigint {
    return KEYS[OFF_RINGS + stationIdx * 12 + colorIdx * 3 + sizeIdx];
}

/**
 * Select a blocker feature.
 *
 * @param slotId - Occupied slot ID.
 * @param colorIdx - Owner's color index.
 * @returns Key for the blocker and its owner.
 */
function blockerKey(slotId: number, colorIdx: number): bigint {
    return KEYS[OFF_BLOCKERS + slotId * 4 + colorIdx];
}

/**
 * Select a base-post feature.
 *
 * @param stationIdx - Numeric station index.
 * @param colorIdx - Owner's color index.
 * @returns Key for the base location and owner.
 */
function basePostKey(stationIdx: number, colorIdx: number): bigint {
    return KEYS[OFF_BASEPOSTS + stationIdx * 4 + colorIdx];
}

/**
 * Select the active-player feature.
 *
 * @param colorIdx - Active player's color index.
 * @returns Key for the side to move.
 */
function sideKey(colorIdx: number): bigint {
    return KEYS[OFF_SIDES + colorIdx];
}

// -------------------------------------------------------------------------
// Public API
// -------------------------------------------------------------------------

/**
 * Combine placed pieces and any active seat, skipping center rings and derived interference flags.
 *
 * @param state - Position whose board and turn to read.
 * @returns Lowercase hexadecimal position key. Pattern, history and draw counters are excluded.
 */
export function computeZobristHash(state: FinityGameState): string {
    let h = 0n;
    const board = state.board;

    // Side to move (only when a valid player is on the clock).
    const ti = state.turnIndex;
    if (ti >= 0 && ti < state.config.playerColors.length) {
        const ci = colorIndex(state.config.playerColors[ti]);
        if (ci >= 0) h ^= sideKey(ci);
    }

    // Stations: base posts and rings.
    for (const name of Object.keys(board.stations)) {
        const st = board.stations[name as keyof typeof board.stations];
        const stationIdx = NAME_TO_NUMBER[st.id];
        if (stationIdx === undefined) continue;

        if (st.basePost) {
            const ci = colorIndex(st.basePost);
            if (ci >= 0) h ^= basePostKey(stationIdx, ci);
        }
        // Ring position IS the size index: [0]=small, [1]=medium, [2]=large.
        if (name === 'C') continue;
        for (let sizeIdx = 0; sizeIdx < st.rings.length; sizeIdx++) {
            const ring = st.rings[sizeIdx];
            if (!ring) continue;
            const ci = colorIndex(ring.color);
            if (ci >= 0) h ^= ringKey(stationIdx, ci, sizeIdx);
        }
    }

    // Slots: arrows (with direction) and blockers. The `blocked` flag is a
    // derived function of arrows, so it is intentionally not hashed.
    for (const slot of board.slots) {
        const c = slot.contains;
        if (!c) continue;
        if (c.type === 'arrow') {
            const pair = SLOT_TO_STATIONS[slot.id];
            const dir: 0 | 1 = pair && c.fromStation === pair[0] ? 0 : 1;
            h ^= arrowKey(slot.id, c.color, dir);
        } else {
            const ci = colorIndex(c.color);
            if (ci >= 0) h ^= blockerKey(slot.id, ci);
        }
    }

    return h.toString(16);
}
