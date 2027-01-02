/**
 * @file Encode pre-move graph and candidate features in the layout shared by training and browser
 * inference.
 *
 * Station edge bits represent adjacency, free channels, first-color directions, other-color
 * directions and a locked pair. Normalize colors relative to the first indicator.
 */
import {
    DRAW_ROUND_LIMIT, getSlotInterferences, SLOT_TO_STATIONS, STATION_SLOTS,
    type ArrowColor, type StationName,
} from '@finity/engine';
import type { Evaluation } from '../search/evaluate';
import { canFinish, type Choice } from '../search/policy';
import { index, kind, popcount, station } from '../search/routes';
import { raceStrength } from '../search/utility';

export const STATIONS = 13;
export const RELATIONS = 7;
export const NODE = 24;
export const GLOBAL = 40;
export const ACTION = 32;
export const VERSION = 1;

export interface Graph {
    /** Packed relation bits at [receiver, neighbor]. The topology is shared across seats. */
    edges: Uint8Array;
    /** [seat, station, feature], including zero rows for stations absent from this board. */
    nodes: Float32Array;
    /** [seat, feature]. */
    context: Float32Array;
}

const degree = Array.from({ length: STATIONS }, (_, i) => Object.keys(STATION_SLOTS[station(i)]));

/**
 * Scale and clip a feature.
 *
 * @param v - Raw feature.
 * @param d - Positive scaling divisor.
 * @returns Ratio limited to the interval from −1 to 1.
 */
const clamp = (v: number, d: number) => Math.max(-1, Math.min(1, v / d));

/**
 * Pack station adjacency, free channels, relative arrow colors and locked pairs alongside seat
 * features.
 *
 * @param e - Evaluation of the current position.
 * @returns Relation bits, seat-by-station rows and global context in engine seat order.
 */
export function encode(e: Evaluation): Graph {
    const { state: s, present, free, controller, occupied, arrowCount } = e.position;
    const n = e.seats.length;
    const edges = new Uint8Array(STATIONS * STATIONS);
    const nodes = new Float32Array(n * STATIONS * NODE);
    const context = new Float32Array(n * GLOBAL);
    const first = s.pathPattern[0];
    const live = e.seats.filter(a => !a.player.finished);
    const order = Array.from({ length: n }, (_, i) => (i + s.turnIndex) % n)
        .filter(i => !e.seats[i].player.finished);
    const blocked = new Float32Array(n * STATIONS);
    const reach = new Uint8Array(STATIONS);
    const need = new Uint8Array(STATIONS);
    for (const slot of s.board.slots) {
        const x = slot.contains;
        if (x?.type !== 'blocker' || slot.blocked) continue;
        const owner = s.config.playerColors.indexOf(x.color);
        for (const st of SLOT_TO_STATIONS[slot.id]) blocked[owner * STATIONS + index[st]]++;
    }
    for (let p = 0; p < 24; p++) {
        const [a, b] = SLOT_TO_STATIONS[p * 3];
        if (!s.board.stations[a] || !s.board.stations[b]) continue;
        const i = index[a], j = index[b], k = p * 4 + (first === 'b' ? 0 : 2);
        const f = present[k], r = present[k ^ 1], g = present[k ^ 2], h = present[k ^ 3];
        const base = 1 | (free[p] ? 2 : 0) | ((f && r) || (g && h) ? 64 : 0);
        edges[i * STATIONS + j] = base | f << 2 | r << 3 | g << 4 | h << 5;
        edges[j * STATIONS + i] = base | r << 2 | f << 3 | h << 4 | g << 5;
    }
    for (const a of live) {
        const route = a.plans[0]?.route;
        for (let j = 1; j < STATIONS; j++) {
            if (a.reachable & 1 << j) reach[j]++;
            if (route && (route.r1 & 1 << j)) need[j]++;
        }
    }
    for (const [offset, seat] of order.entries()) {
        const a = e.seats[seat], p = a.player, route = a.plans[0]?.route;
        const left = e.seats[order[(offset + 1) % order.length]].player;
        const right = e.seats[order[(offset + order.length - 1) % order.length]].player;
        const best = a.plans[0]?.cost ?? 20;
        const me = p.color;
        let locks = 0, exposed = 0, frontier = 0, tactics = 0;
        for (let j = 0; j < STATIONS; j++) {
            const name = station(j);
            const st = s.board.stations[name];
            if (!st) continue;
            const bit = 1 << j;
            const visits = route ? +(!!(route.r1 & bit)) + +(!!(route.r2 & bit)) + +(!!(route.r3 & bit)) : 0;
            let space = 0, available = 0, paired = 0, exposedHere = 0, extension = 0;
            for (const to of degree[j] as StationName[]) {
                const l = index[to];
                const mask = edges[j * STATIONS + l];
                if (!mask) continue;
                const k = kind(name, to, first);
                space += free[k >>> 2];
                available += +!!(mask & 2);
                paired += +!!(mask & 64);
                exposedHere += a.vulnerable[k] + a.vulnerable[k ^ 2];
                extension = Math.max(extension, a.extend[k], a.extend[k ^ 2]);
                tactics += a.finishArrows[k] + a.finishArrows[k ^ 2];
                if ((mask & 64) && (p.control & bit) && (p.control & (1 << l))) locks++;
            }
            exposed += exposedHere;
            frontier = Math.max(frontier, extension);
            const reachMe = +!!(a.reachable & bit);
            let rivalBlocks = 0;
            for (let q = 0; q < n; q++) if (q !== seat) rivalBlocks += blocked[q * STATIONS + j];
            nodes.set([
                1, +(name === p.base), +(!!st.basePost && st.basePost !== me), +(j === 0), +(j > 0 && j < 7),
                +(controller[j] === me), +(!!controller[j] && controller[j] !== me),
                p.rings[j] / 3, (occupied[j] - p.rings[j]) / 3, +(j !== 0 && st.rings[2]?.color === me),
                left.rings[j] / 3, right.rings[j] / 3, reachMe, (reach[j] - reachMe) / 3,
                visits / 3, Math.max(0, visits - p.rings[j]) / 3, (need[j] - +(visits > 0)) / 3,
                paired / 3, available / 5, space / 12, exposedHere / 3, extension / 8,
                blocked[seat * STATIONS + j] / 2, rivalBlocks / 3,
            ], (seat * STATIONS + j) * NODE);
        }
        const other = Math.max(...live.filter(x => x !== a).map(x => x.value));
        const value = raceStrength(e, a);
        const start = seat * GLOBAL;
        context.set([
            +(n === 2), +(n === 3), +(n === 4), live.length / 4,
            +(offset === 0), +(offset === 1), +(offset === 2), +(offset === 3),
            p.count / 8, a.safeRings / 8, (p.count - a.safeRings) / 5, a.worstCut / 5,
            popcount(p.control) / 6, popcount(a.reachable) / 8, a.secureExits / 3,
            locks / 6, exposed / 6, a.longest / 8, frontier / 8, +(canFinish(a)),
            tactics / 4, popcount(a.finishRings) / 3, popcount(a.finishBases) / 3,
            (15 - best) / 15, (a.plans[0]?.missing ?? 15) / 15,
            Math.min(5, (a.plans[2]?.cost ?? best + 5) - best) / 5,
            a.value / 20, value / 20, clamp(a.value - other, 12),
            arrowCount / 30, +(arrowCount >= 20), s.turnsSinceRingChange / (n * DRAW_ROUND_LIMIT),
        ], start);
        for (let j = 0; j < 8; j++) context[start + 32 + j] = +(s.pathPattern[j] === first);
    }
    return { edges, nodes, context };
}

/**
 * Count open slots lost to a placement's interference.
 *
 * @param e - Evaluation of the current position.
 * @param slot - Proposed placement slot.
 * @returns Counts of affected channels and those that are last on their pair.
 */
function channelCounts(e: Evaluation, slot: number) {
    let denied = 0, last = 0;
    for (const i of getSlotInterferences(slot)) {
        const s = e.position.state.board.slots[i];
        const [a, b] = SLOT_TO_STATIONS[i];
        if (s.blocked || s.contains || !e.position.state.board.stations[a] || !e.position.state.board.stations[b]) continue;
        denied++;
        if (e.position.free[Math.floor(i / 3)] === 1) last++;
    }
    return [denied, last];
}

/**
 * Write two endpoint indices and ACTION pre-move features into a candidate row.
 *
 * @param e - Evaluation of the current position.
 * @param c - Legal move and its static priority.
 * @param rank - Zero-based rank before learned reordering.
 * @param out - Destination with space for ACTION + 2 numbers.
 * @param start - First element offset in the destination.
 * @returns No value.
 */
export function encodeAction(e: Evaluation, c: Choice, rank: number, out: Float32Array, start: number) {
    const { position: pos, seats } = e, { state: s, present } = pos;
    const self = seats[s.turnIndex], m = c.move, add = m.pieceToAdd, take = m.pieceToRemove;
    const x = add ?? take!;
    const slot = x.type === 'arrow' || x.type === 'blocker' ? x.slotId : -1;
    const [from, to] = x.type === 'arrow' ? [x.fromStation, x.toStation] : x.type === 'blocker'
        ? SLOT_TO_STATIONS[slot] : x.type === 'basePost' ? [self.player.base, x.toStation] : [m.station!, m.station!];
    const [denied, last] = slot >= 0 && m.type === 'place' ? channelCounts(e, slot) : [0, 0];
    const color: ArrowColor | undefined = x.type === 'arrow' ? x.color : undefined;
    const k = x.type === 'arrow' ? kind(from, to, x.color) : -1;
    const old = take?.type === 'arrow' ? kind(take.fromStation, take.toStation, take.color) : -1;
    let danger = 0, help = 0, breaking = 0;
    for (const a of seats) {
        if (a === self || a.player.finished) continue;
        if (k >= 0) {
            help = Math.max(help, a.extend[k]);
            danger += a.finishArrows[k];
        }
        if (old >= 0 && a.finishSupport?.[old]) breaking++;
    }
    out.set([
        index[from], index[to],
        +(add?.type === 'ring'), +(add?.type === 'basePost'), +(add?.type === 'blocker'),
        +(add?.type === 'arrow' && !take), +(add?.type === 'arrow' && !!take), +!add,
        +(take?.type === 'blocker'), +(color === s.pathPattern[0]), +(color === s.pathPattern[7]),
        +(slot >= 0 && slot % 3 === 1), slot >= 0 ? pos.free[Math.floor(slot / 3)] / 3 : 0,
        denied / 4, last / 3, k < 0 ? 0 : present[k ^ 1],
        k < 0 ? 0 : self.extend[k] / 8, old < 0 ? 0 : self.dependent[old] / 5,
        k < 0 ? 0 : self.dependent[k ^ 1] / 5, c.cut / 5, +c.finish,
        Math.min(1, danger), help / 8, Math.min(1, breaking), clamp(c.priority, 8),
        1 / (rank + 1), Math.exp(-rank / 8), +(rank < 20), +(to === 'C'), +(from === 'C'),
        +(take?.type === 'blocker' && !s.board.slots[take.slotId].blocked),
        take?.type === 'blocker' ? pos.free[Math.floor(take.slotId / 3)] / 3 : 0,
        +(slot >= 0 && s.board.slots[slot].blocked), +(pos.arrowCount >= 20),
    ], start);
}
