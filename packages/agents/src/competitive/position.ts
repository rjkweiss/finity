/**
 * @file Index holdings, arrow directions, station control and channel capacity for repeated
 * evaluation within a position.
 */

import { basePostStation, SLOT_TO_STATIONS, stationControlledBy } from '@finity/engine';
import type { FinityGameState, PlayerColor, StationName } from '@finity/engine';
import { index, kind, popcount } from './routes';

export const DEFAULT_BASE_PRESSURE: boolean = true;

export interface Holdings {
    color: PlayerColor;
    base: StationName;
    count: number; // only non-center rings can support intermediate visits
    rings: Uint8Array;
    r1: number;
    r2: number;
    r3: number;
    control: number;
    finished: boolean;
}

export interface Position {
    state: FinityGameState;
    /** Two-player preference for blockers near opposing bases. */
    basePressure: boolean;
    players: Holdings[];
    present: Uint8Array;
    arrows: Int32Array;
    /** Number of immediately usable channels, excluding occupied or interfered slots. */
    free: Uint8Array;
    /** Channel shortfall for a given pair and its required directed arrow subset. */
    shortage: Uint8Array;
    /** Smallest number of slots needed after exploiting possible reversals. */
    added: Uint8Array;
    occupied: Uint8Array;
    /** Exposure when a link will never have enough room for reversible pairs. */
    pairingRisk: Float32Array;
    arrowCount: number;
    controller: (PlayerColor | null)[];
}

const additional = new Uint8Array(256);
for (let have = 0; have < 16; have++) {
    for (let need = 0; need < 16; need++) {
        const surplus = have & ~need;
        const canFlip = ((surplus & 5) << 1) | ((surplus & 10) >>> 1);
        additional[(have << 4) | need] = popcount(need & ~(have | canFlip));
    }
}

/**
 * Build compact masks and per-link capacity tables from the board.
 *
 * @param state - Current game position.
 * @param basePressure - Enable two-player pressure scoring around opposing bases.
 * @returns Position retaining the input state and indexed player holdings.
 */
export function describe(state: FinityGameState, basePressure = DEFAULT_BASE_PRESSURE): Position {
    const players = state.config.playerColors.map((color): Holdings => ({
        color, base: basePostStation(state, color)!, count: 0,
        rings: new Uint8Array(13), r1: 0, r2: 0, r3: 0, control: 0,
        finished: state.winners.includes(color) || state.defaulted.includes(color),
    }));
    const occupied = new Uint8Array(13);
    const controller: (PlayerColor | null)[] = new Array(13).fill(null);
    for (const st of Object.values(state.board.stations)) {
        if (st.id === 'C') continue;
        const n = index[st.id];
        controller[n] = stationControlledBy(st);
        for (const ring of st.rings) {
            if (!ring) continue;
            occupied[n]++;
            const owner = players[state.config.playerColors.indexOf(ring.color)];
            const copies = ++owner.rings[n];
            owner.count++;
            if (copies === 1) owner.r1 |= 1 << n;
            if (copies === 2) owner.r2 |= 1 << n;
            if (copies === 3) owner.r3 |= 1 << n;
        }
        if (controller[n]) players[state.config.playerColors.indexOf(controller[n]!)].control |= 1 << n;
    }
    const present = new Uint8Array(96);
    const pairingRisk = new Float32Array(384);
    const arrows = new Int32Array(3);
    const free = new Uint8Array(24);
    let arrowCount = 0;
    for (const slot of state.board.slots) {
        const a = slot.contains;
        if (!a) {
            if (!slot.blocked) free[Math.floor(slot.id / 3)]++;
        } else if (a.type === 'arrow') {
            const k = kind(a.fromStation, a.toStation, a.color);
            present[k] = 1;
            arrows[k >>> 5] |= 1 << k;
            arrowCount++;
        }
    }
    const shortage = new Uint8Array(384);
    const added = new Uint8Array(384);
    for (let pair = 0; pair < 24; pair++) {
        const have = (arrows[pair >>> 3] >>> ((pair & 7) * 4)) & 15;
        for (let need = 1; need < 15; need++) {
            const n = (pair << 4) + need;
            added[n] = additional[(have << 4) + need];
            shortage[n] = Math.max(0, added[n] - free[pair]);
            // The centre can be left for the final move. Elsewhere a route using
            // both colours needs four slots to lock them both, and there are three.
            if (pair < 6) continue;
            const lock = ((need & 3) ? 3 : 0) | ((need & 12) ? 12 : 0);
            const space = free[pair] - additional[(have << 4) + lock];
            if (lock === 15) pairingRisk[n] = 1.45;
            else if (space < 0) pairingRisk[n] = 1.25;
            else if ((need & lock) !== lock && (have & lock) !== lock) pairingRisk[n] = 0.35;
        }
    }
    return {
        state, basePressure: basePressure && state.config.boardSize === 2,
        players, controller, present, arrows, free, shortage, added, occupied, pairingRisk, arrowCount,
    };
}

/**
 * Read the endpoint indicated by an arrow's direction bit.
 *
 * @param k - Encoded arrow kind.
 * @returns Destination station name.
 */
export function destination(k: number): StationName {
    return SLOT_TO_STATIONS[3 * (k >>> 2)][1 - (k & 1)];
}
