/**
 * @file Precompute candidate routes and compact piece requirements by topology, pattern and starting
 * station.
 */

import {
    buildTopology, NAME_TO_NUMBER, NUMBER_TO_NAME, SLOT_TO_STATIONS, STATION_SLOTS,
} from '@finity/engine';
import type { ArrowColor, FinityGameState, StationName, StationNumber } from '@finity/engine';

export const index = NAME_TO_NUMBER;

/**
 * Look up an engine station by number.
 *
 * @param i - Valid station number.
 * @returns Station name at that index.
 */
export const station = (i: number): StationName => NUMBER_TO_NAME[i as StationNumber];

/**
 * Pack a station pair, color and direction into one index. XOR with 1 reverses the crossing.
 *
 * @param from - Starting station.
 * @param to - Adjacent destination.
 * @param color - Black or white arrow color.
 * @returns Arrow kind from 0 through 95.
 */
export function kind(from: StationName, to: StationName, color: ArrowColor): number {
    const slot = STATION_SLOTS[from][to]!.C;
    return 4 * Math.floor(slot / 3) + (color === 'b' ? 0 : 2) + Number(SLOT_TO_STATIONS[slot][0] !== from);
}

/**
 * Count set bits in one 32-bit word.
 *
 * @param v - Signed or unsigned bit mask.
 * @returns Number of one bits.
 */
export function popcount(v: number): number {
    v -= (v >>> 1) & 0x55555555;
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export interface Route {
    /** Index 0 is the base. Index 8 is C. */
    path: StationName[];
    /** At least 1, 2 or 3 rings needed at each station. */
    r1: number;
    r2: number;
    r3: number;
    /** 96 different kinds of arrow packed in three words. */
    a0: number;
    a1: number;
    a2: number;
    /** One (pair * 16 + required arrow subset) per used link. */
    links: number[];
    kinds: number[];
    /** An extra offset of 96 marks a counter-arrow included in the plan. */
    exposure: number[];
}

/**
 * Index eight-step plans to C. Repeated intermediate visits require extra rings while identical
 * crossings reuse an arrow.
 *
 * @param s - State providing the topology and pattern.
 * @param start - Starting station for every plan.
 * @returns Candidate routes and six packed requirement words per route.
 */
function enumerate(s: FinityGameState, start: StationName) {
    const graph = buildTopology(s.config.boardSize).stationSlotMapping;
    const routes: Route[] = [];
    const path: StationName[] = [start];
    const visits = new Uint8Array(13);
    const arrows = new Int32Array(3);
    const need = new Uint8Array(24);
    const kinds: number[] = [];

    /**
     * Extend a candidate route while tracking ring and crossing requirements.
     *
     * @param step - Number of completed crossings.
     * @param r1 - Stations needing one or more rings.
     * @param r2 - Stations needing two or more rings.
     * @param r3 - Stations needing three rings.
     * @returns No value.
     */
    function visit(step: number, r1: number, r2: number, r3: number) {
        if (step === 8) {
            const links: number[] = [];
            for (let j = 0; j < need.length; j++) if (need[j]) links.push(16 * j + need[j]);
            routes.push({
                path: path.slice(), r1, r2, r3, a0: arrows[0], a1: arrows[1], a2: arrows[2],
                links, kinds: kinds.slice(),
                exposure: kinds.map(k => arrows[k >>> 5] & (1 << (k ^ 1)) ? k + 96 : k),
            });
            return;
        }
        const from = path[step];
        for (const to of Object.keys(graph[from]) as StationName[]) {
            if ((to === 'C') !== (step === 7)) continue;
            const id = index[to];
            if (visits[id] >= 3) continue;
            const k = kind(from, to, s.pathPattern[step]);
            const link = k >>> 2;
            const old = need[link];
            const next = old | (1 << (k & 3));
            if (next === 15) continue; // four different arrows cannot fit in three slots
            const fresh = next !== old;
            if (fresh) {
                kinds.push(k);
                arrows[k >>> 5] |= 1 << k;
                need[link] = next;
            }
            const n = ++visits[id];
            const b = to === 'C' ? 0 : 1 << id;
            path.push(to);
            visit(step + 1, n === 1 ? r1 | b : r1, n === 2 ? r2 | b : r2, n === 3 ? r3 | b : r3);
            path.pop();
            visits[id]--;
            if (fresh) {
                kinds.pop();
                arrows[k >>> 5] &= ~(1 << k);
                need[link] = old;
            }
        }
    }
    visit(0, 0, 0, 0);
    // The evaluator discards most routes after the six mask comparisons.
    // Keep that data contiguous so rejected walks never need object traversal.
    const masks = new Int32Array(6 * routes.length);
    routes.forEach((r, i) => masks.set([r.r1, r.r2, r.r3, r.a0, r.a1, r.a2], i * 6));
    return { routes, masks };
}

// Keep a bounded number of pattern/board combinations for warm turns in a game.
const catalog = new Map<string, Map<StationName, ReturnType<typeof enumerate>>>();

/**
 * Reuse enumerated routes for a board, pattern and starting post.
 *
 * @param s - State supplying the board size and pattern.
 * @param base - Starting station to look up.
 * @returns Shared route list and packed masks for planning.
 */
export function routesFrom(s: FinityGameState, base: StationName) {
    const key = s.config.boardSize + s.pathPattern.join('');
    let sets = catalog.get(key);
    if (!sets) {
        if (catalog.size >= 4) catalog.delete(catalog.keys().next().value!);
        sets = new Map();
        catalog.set(key, sets);
    }
    let routes = sets.get(base);
    if (!routes) {
        routes = enumerate(s, base);
        sets.set(base, routes);
    }
    return routes;
}
