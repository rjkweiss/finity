/**
 * @file Estimate each seat's progress, route costs and vulnerability to cuts from the current board.
 */

import { DRAW_ROUND_LIMIT, legalPaths, SLOT_TO_STATIONS, STATION_SLOTS } from '@finity/engine';
import type { ArrowColor, FinityGameState, PlayerColor, StationName } from '@finity/engine';
import { describe, destination, type Holdings, type Position } from './position';
import { index, kind, popcount, routesFrom, station, type Route } from './routes';

export interface Weights {
    /** Reward reducing the number of useful moves needed to complete a route. */
    plan: number;
    /** Value of rings, longest supported prefix and frontier. */
    progress: number;
    /** Value of locks and price of vulnerability to a single cut. */
    safety: number;
    /** High points, safe exits and access to the board. */
    control: number;
}
export const DEFAULT_WEIGHTS: Readonly<Weights> = Object.freeze({
    plan: 1, progress: 1, safety: 1, control: 1,
});

export interface Plan {
    route: Route;
    missing: number;
    cost: number;
}

export interface Assessment {
    player: Holdings;
    plans: Plan[];
    /** Potential wins by ring, arrow or reversal. Legality is checked by the engine. */
    finishRings: number;
    finishArrows: Uint8Array;
    /** Starts with a complete supported walk. The engine still checks base legality. */
    finishBases: number;
    /** Already-placed crossings used by at least one prospective one-move win. */
    finishSupport?: Uint8Array;
    longest: number;
    reachable: number;
    extend: Uint8Array;
    /** Number of this player's rings dependent on each single oriented bridge. */
    dependent: Uint8Array;
    vulnerable: Uint8Array;
    worstCut: number;
    safeRings: number;
    secureExits: number;
    value: number;
    /** Only populated on request, outside the search tree. */
    raw?: Weights;
}

export interface Evaluation {
    position: Position;
    seats: Assessment[];
}

/**
 * Allocate empty route lists, masks and support counts for one seat.
 *
 * @param player - Player whose options will be evaluated.
 * @returns Zeroed assessment retaining the player's holdings.
 */
function blank(player: Holdings): Assessment {
    return {
        player, plans: [], finishRings: 0, finishArrows: new Uint8Array(96), finishBases: 0,
        longest: 0, reachable: 0, extend: new Uint8Array(96), dependent: new Uint8Array(96),
        vulnerable: new Uint8Array(96), worstCut: 0, safeRings: 0, secureExits: 0, value: 0,
    };
}

/**
 * Check control at a crossing's destination.
 *
 * @param pos - Indexed board and player holdings.
 * @param me - Player to exclude.
 * @param to - Destination station.
 * @returns True when another active player holds the high point.
 */
function opponentControls(pos: Position, me: PlayerColor, to: StationName) {
    const other = pos.controller[index[to]];
    return !!other && other !== me && !pos.state.winners.includes(other) && !pos.state.defaulted.includes(other);
}

const neighbors = Object.fromEntries(Object.entries(STATION_SLOTS).map(
    ([id, slots]) => [id, Object.keys(slots)],
)) as Record<StationName, StationName[]>;

/**
 * Traverse matching arrows, consuming ring support at each intermediate departure.
 *
 * @param pos - Indexed board and player holdings.
 * @param p - Holdings supplying the rings.
 * @param start - First station, defaulting to the player's base.
 * @param finishesOnly - Restrict output to eight-step completions.
 * @returns Station sequences including the start, optionally limited to finishes at C.
 */
export function supportedWalks(pos: Position, p: Holdings, start = p.base, finishesOnly = false) {
    const paths: StationName[][] = [];
    const visits = new Uint8Array(13);
    const path: StationName[] = [start];
    const { state, present } = pos;

    /**
     * Backtrack over the next pattern color and restore visit counts on return.
     *
     * @param from - Current endpoint.
     * @param step - Number of crossings already taken.
     * @returns No value.
     */
    function visit(from: StationName, step: number) {
        if (!finishesOnly || from === 'C' && step === 8) paths.push(path.slice());
        if (step === 8 || from === 'C') return;
        const n = index[from];
        if (step && visits[n] >= p.rings[n]) return;
        if (step) visits[n]++;
        for (const to of neighbors[from]) {
            if (to === 'C' ? step !== 7 : finishesOnly && step === 7) continue;
            if (!present[kind(from, to, state.pathPattern[step])]) continue;
            path.push(to);
            visit(to, step + 1);
            path.pop();
        }
        if (step) visits[n]--;
    }
    visit(start, 0);
    return paths;
}

/**
 * Intersect paths to each stack to identify cuts shared by all support routes.
 *
 * @param pos - Indexed board and player holdings.
 * @param a - Seat assessment to populate with dependencies and reachable stations.
 * @returns Frontier, readiness, pair safety and exit counts after updating the assessment.
 */
function support(pos: Position, a: Assessment) {
    const { state, present } = pos;
    const p = a.player;
    const cuts = new Int32Array(13 * 3).fill(-1);
    const used = new Uint8Array(96);
    let frontier = 0;
    let longestReady = 0;
    for (const path of supportedWalks(pos, p)) {
        const depth = path.length - 1;
        const end = path[depth];
        const id = index[end];
        a.reachable |= 1 << id;
        a.longest = Math.max(a.longest, depth);
        let b0 = 0, b1 = 0, b2 = 0;
        let visits = 0;
        for (let j = 0; j < depth; j++) {
            const k = kind(path[j], path[j + 1], state.pathPattern[j]);
            used[k] = 1;
            if (k < 32) b0 |= 1 << k;
            else if (k < 64) b1 |= 1 << k;
            else b2 |= 1 << k;
            if (path[j + 1] === end) visits++;
        }
        cuts[3 * id] &= b0;
        cuts[3 * id + 1] &= b1;
        cuts[3 * id + 2] &= b2;
        if (depth >= 8 || end === 'C') continue;
        if (p.rings[id] < visits) {
            if (end !== p.base && pos.occupied[id] < 3) frontier |= 1 << id;
            continue;
        }
        longestReady = Math.max(longestReady, depth);
        for (const to of neighbors[end]) {
            if (!state.board.stations[to] || (to === 'C') !== (depth === 7)) continue;
            const k = kind(end, to, state.pathPattern[depth]);
            a.extend[k] = Math.max(a.extend[k], depth + 1);
        }
    }

    let unprotected = 0, securePairs = 0;
    for (let k = 0; k < 96; k++) {
        if (!used[k]) continue;
        const vulnerable = !present[k ^ 1] || opponentControls(pos, p.color, destination(k));
        if (vulnerable) a.vulnerable[k] = 1;
        else if (!(k & 1) || !used[k ^ 1]) securePairs++;
    }
    for (let n = 1; n < 13; n++) {
        if (!p.rings[n] || !(a.reachable & (1 << n))) continue;
        let exposed = false;
        for (let w = 0; w < 3; w++) {
            let mask = cuts[3 * n + w];
            while (mask) {
                const k = w * 32 + 31 - Math.clz32(mask & -mask);
                a.dependent[k] += p.rings[n];
                if (a.vulnerable[k]) {
                    exposed = true;
                    a.worstCut = Math.max(a.worstCut, a.dependent[k]);
                }
                mask &= mask - 1;
            }
        }
        if (exposed) unprotected += p.rings[n];
    }
    a.safeRings = p.count - unprotected;
    let exits = 0, options = 0;
    for (const to of Object.keys(STATION_SLOTS[p.base]) as StationName[]) {
        if (to === 'C' || !state.board.stations[to]) continue;
        const k = kind(p.base, to, state.pathPattern[0]);
        const space = pos.free[k >>> 2];
        if (present[k] && !a.vulnerable[k]) a.secureExits++;
        if (present[k]) exits++;
        if (space > 0 || present[k] || present[k ^ 1]) options++;
    }
    return { frontier: popcount(frontier), longestReady, securePairs, unprotected, exits, options };
}

/**
 * Test alternative base locations for already supported complete routes.
 *
 * @param pos - Indexed board and player holdings.
 * @param a - Seat assessment updated with crossings that support a finish.
 * @returns Bit mask of starting stations with a finish.
 */
function baseFinishes(pos: Position, a: Assessment): number {
    const p = a.player;
    if (p.count < 7) return 0;
    const { state } = pos;
    let starts = 0;
    let last = false;
    for (const slot of state.board.slots) {
        const x = slot.contains;
        if (x?.type !== 'arrow') continue;
        if (x.toStation === 'C') {
            if (x.color === state.pathPattern[7] && p.rings[index[x.fromStation]]) last = true;
        } else if (x.fromStation !== 'C' && x.color === state.pathPattern[0]
            && p.rings[index[x.toStation]] && !state.board.stations[x.fromStation].basePost) {
            starts |= 1 << index[x.fromStation];
        }
    }
    if (!last) return 0;
    let wins = 0;
    while (starts) {
        const n = 31 - Math.clz32(starts & -starts);
        for (const path of supportedWalks(pos, p, station(n), true)) {
            wins |= 1 << n;
            const used = a.finishSupport ??= new Uint8Array(96);
            for (let j = 0; j < 8; j++) used[kind(path[j], path[j + 1], state.pathPattern[j])] = 1;
        }
        starts &= starts - 1;
    }
    return wins;
}

const PLAN_LIMIT = 10;

/**
 * Retain up to ten low-cost routes and track single-piece finishing opportunities.
 *
 * @param pos - Indexed board and player holdings.
 * @param a - Seat assessment whose plans and finish masks to populate.
 * @returns No value.
 */
function plan(pos: Position, a: Assessment) {
    const p = a.player;
    const baseBit = 1 << index[p.base];
    const [a0, a1, a2] = pos.arrows;
    const plans = a.plans;
    let cap = Infinity;
    let closed1 = 0, closed2 = 0, closed3 = 0;
    for (let i = 1; i < 13; i++) {
        const enemy = pos.occupied[i] - p.rings[i];
        if (enemy > 0) closed3 |= 1 << i;
        if (enemy > 1) closed2 |= 1 << i;
        if (enemy > 2) closed1 |= 1 << i;
    }
    a.finishBases = baseFinishes(pos, a);
    const { routes, masks } = routesFrom(pos.state, p.base);
    const arrowRisk = new Float32Array(192);
    for (let k = 0; k < 96; k++) {
        const to = destination(k);
        if (to === 'C') continue;
        // Even a doubled pair can be dismantled by the controller at its destination.
        if (opponentControls(pos, p.color, to)) arrowRisk[k] = arrowRisk[k + 96] = 1.1;
        else if (!pos.present[k ^ 1]) arrowRisk[k] = pos.present[k] ? 0.44 : 0.21;
    }
    const lockWeight = pos.players.length > 2 ? 1 : 0.55;
    const channelPrice = pos.arrowCount >= 20 ? 1.5 : 2.5;
    for (let i = 0, j = 0; i < routes.length; i++, j += 6) {
        const m1 = masks[j] & ~p.r1, m2 = masks[j + 1] & ~p.r2, m3 = masks[j + 2] & ~p.r3;
        const rings = popcount(m1) + popcount(m2) + popcount(m3);
        const lo = masks[j + 3] & ~a0, mid = masks[j + 4] & ~a1, hi = masks[j + 5] & ~a2;
        const missing = rings + popcount(lo) + popcount(mid) + popcount(hi);
        if (missing > 1 && missing >= cap) continue;
        const r = routes[i];
        if (missing === 1) {
            if (rings) {
                if (!(r.r1 & closed1 || r.r2 & closed2 || r.r3 & closed3)) a.finishRings |= (m1 | m2 | m3) & ~baseBit;
            } else {
                const k = lo ? 31 - Math.clz32(lo) : mid ? 63 - Math.clz32(mid) : 95 - Math.clz32(hi);
                if (pos.free[k >>> 2] || pos.present[k ^ 1]) a.finishArrows[k] = 1;
            }
            // This includes the bridge to C. Reversing it can stop a win even
            // when no stack is detached. Confirm every actual finish with applyMove.
            const used = a.finishSupport ??= new Uint8Array(96);
            for (const k of r.kinds) if (pos.present[k]) used[k] = 1;
        }
        // These are costs for planning, not additional rules. An occupied base can
        // be vacated and reoccupied. Blockers can leave and enemy rings can fall.
        let cost = missing;
        if ((m1 | m2 | m3) & baseBit) cost += 2.25;
        cost += 3.2 * popcount((r.r1 & closed1) | (r.r2 & closed2) | (r.r3 & closed3));
        if (cost >= cap) continue;
        let pairing = 0;
        for (let j = 0; j < r.links.length; j++) {
            const entry = r.links[j];
            cost += pos.shortage[entry] * channelPrice;
            pairing += pos.pairingRisk[entry];
        }
        if (cost >= cap) continue;
        let risk = pairing * lockWeight;
        for (let k = 0; k < r.exposure.length; k++) risk += arrowRisk[r.exposure[k]];
        cost += Math.min(1, Math.max(0, missing - 1) * 0.42) * risk;
        if (cost >= cap) continue;
        let at = plans.length;
        while (at > 0 && plans[at - 1].cost > cost) at--;
        plans.splice(at, 0, { route: r, missing, cost });
        if (plans.length >= PLAN_LIMIT) {
            plans.length = PLAN_LIMIT;
            cap = plans[PLAN_LIMIT - 1].cost;
        }
    }
}

/**
 * Price enemy blockers at the base and controlled stations, discounting removable blockers.
 *
 * @param pos - Indexed board and player holdings.
 * @param p - Seat whose approaches to inspect.
 * @returns Nonnegative penalty, zero when pressure scoring is off.
 */
function pressureCost(pos: Position, p: Holdings) {
    if (!pos.basePressure) return 0;
    let cost = 0;
    for (const slot of pos.state.board.slots) {
        const piece = slot.contains;
        if (piece?.type !== 'blocker' || piece.color === p.color || slot.blocked) continue;
        const ends = SLOT_TO_STATIONS[slot.id];
        if (ends.includes('C')) continue;
        const price = ends.includes(p.base) ? 0.60 : ends.some(x => p.control & (1 << index[x])) ? 0.23 : 0;
        cost += price * (pos.free[Math.floor(slot.id / 3)] === 0 ? 1 : 0.57);
    }
    return (pos.arrowCount >= 20 ? 0.32 : 1) * cost;
}

/**
 * Combine planning, progress, safety and control into a seat score.
 *
 * @param pos - Indexed board and player holdings.
 * @param p - Player holdings.
 * @param w - Weights of the four score components.
 * @param explain - Retain raw component values for explanations.
 * @returns Scored assessment, or an empty assessment for a retired seat.
 */
function assess(pos: Position, p: Holdings, w: Weights, explain = false): Assessment {
    const a = blank(p);
    if (p.finished) return a;
    const s = support(pos, a);
    plan(pos, a);
    const best = a.plans[0]?.cost ?? 20;
    // A second viable finish matters more than a pile of unused rings.
    const alternatives = a.plans.slice(1).reduce((sum, x) => sum + Math.exp(1.6 * (best - x.cost)), 0);
    const planning = (15 - best) + 0.28 * Math.log1p(alternatives)
        + (best < 3 ? (3 - best) * 1.45 : 0);
    const progress = 0.32 * p.count + 0.15 * Math.min(a.longest, 7) + 0.16 * s.longestReady
        + 0.27 * s.frontier + 0.47 * Math.min(1, s.exits);
    const safety = 0.62 * Math.min(1, a.secureExits) + 0.42 * s.securePairs
        - 0.72 * a.worstCut - 0.32 * s.unprotected;
    const control = -pressureCost(pos, p) + 0.26 * popcount(p.control) + 0.12 * Math.min(3, s.options)
        - (s.options === 0 ? 1.8 : 0) - (!a.secureExits && s.options === 1 ? 0.43 : 0);
    a.value = w.plan * planning + w.progress * progress + w.safety * safety + w.control * control;
    if (explain) a.raw = { plan: planning, progress, safety, control };
    return a;
}

/**
 * Describe the board once and evaluate each player in turn order.
 *
 * @param state - Current game position.
 * @param weights - Complete component weights, defaulting to DEFAULT_WEIGHTS.
 * @param basePressure - Whether blockers near opposing bases affect the estimate.
 * @returns Shared position and per-seat assessments.
 */
export function evaluatePosition(state: FinityGameState, weights: Weights = DEFAULT_WEIGHTS, basePressure?: boolean): Evaluation {
    const position = describe(state, basePressure);
    return { position, seats: position.players.map(p => assess(position, p, weights)) };
}

/**
 * Discount the duel score gap near a forced draw.
 *
 * @param e - Evaluation of the current position.
 * @param seat - Fixed duel seat index, zero or one.
 * @returns Evaluation difference from the chosen seat's perspective.
 */
export function advantage(e: Evaluation, seat: number): number {
    const { state } = e.position;
    const gap = e.seats[seat].value - e.seats[1 - seat].value;
    const left = DRAW_ROUND_LIMIT * state.config.playerColors.length - state.turnsSinceRingChange;
    // A lead is worth less when a forced draw is about to arrive.
    return gap * (left < 5 ? 0.38 + 0.124 * left : 1);
}

/**
 * Decode a directed, colored connection.
 *
 * @param k - Encoded arrow kind.
 * @returns Source, destination and arrow color.
 */
function crossing(k: number) {
    return {
        fromStation: destination(k ^ 1), toStation: destination(k),
        color: (k & 2 ? 'w' : 'b') as ArrowColor,
    };
}

/**
 * Inspect deficiencies of the cheapest plan.
 *
 * @param a - Seat assessment containing ranked plans.
 * @param pos - Indexed board and player holdings.
 * @returns Missing stacks and crossings with capacity information, or undefined without a plan.
 */
function missingPieces(a: Assessment, pos: Position) {
    const r = a.plans[0]?.route;
    if (!r) return;
    const rings = [];
    for (let n = 1; n < 13; n++) {
        const bit = 1 << n;
        const visits = Number(!!(r.r1 & bit)) + Number(!!(r.r2 & bit)) + Number(!!(r.r3 & bit));
        const count = visits - a.player.rings[n];
        if (count > 0) rings.push({
            station: station(n), count, room: 3 - pos.occupied[n], underOwnPost: a.player.base === station(n),
        });
    }
    const bridges = r.kinds.filter(k => !pos.present[k]).map(k => {
        const demand = r.links.find(entry => (entry >>> 4) === (k >>> 2))!;
        return {
            ...crossing(k), openSlots: pos.free[k >>> 2], counterArrowPresent: !!pos.present[k ^ 1],
            // A counter-arrow may be needed in its own right on a later visit.
            // Count any remaining shortage for this entire link after possible flips.
            extraChannelsNeeded: pos.shortage[demand],
        };
    });
    return { rings, bridges };
}

/**
 * Expose heuristic contributions, vulnerable connections and up to three plans per seat.
 *
 * @param state - Current game position.
 * @param weights - Optional component weight overrides.
 * @param basePressure - Whether to account for pressure on bases.
 * @returns Seat-ordered explanations for inspection. The engine decides legality.
 */
export function explainPosition(state: FinityGameState, weights?: Partial<Weights>, basePressure?: boolean) {
    const position = describe(state, basePressure);
    const w = { ...DEFAULT_WEIGHTS, ...weights };
    const seats = position.players.map(p => assess(position, p, w, true));

    /**
     * Calculate one component of the reported score.
     *
     * @param raw - Unweighted features of this player.
     * @param key - Component name to extract.
     * @returns Raw value, weight and weighted contribution.
     */
    const term = (raw: Weights, key: keyof Weights) => ({
        raw: raw[key], weight: w[key], contribution: raw[key] * w[key],
    });
    return seats.map(a => ({
        color: a.player.color, base: a.player.base, finished: a.player.finished,
        components: a.raw && {
            plan: term(a.raw, 'plan'), progress: term(a.raw, 'progress'),
            safety: term(a.raw, 'safety'), control: term(a.raw, 'control'),
        },
        value: a.value, supportedCrossings: a.longest, ringsOutsideCenter: a.player.count,
        safeRings: a.safeRings, singleCutRisk: a.worstCut, secureExits: a.secureExits,
        criticalBridges: Array.from(a.dependent, (rings, k) => ({ k, rings }))
            .filter(({ k, rings }) => rings && a.vulnerable[k])
            .sort((x, y) => y.rings - x.rings)
            .map(({ k, rings }) => ({
                ...crossing(k), ringsAtRisk: rings, paired: !!position.present[k ^ 1],
                highPoint: position.controller[index[destination(k)]]
            })),
        bestPlanNeeds: missingPieces(a, position),
        winningPath: state.winners.includes(a.player.color)
            ? legalPaths(state, a.player.color).find(p => p.length === 9 && p[8] === 'C')?.slice() : undefined,
        reachable: Array.from({ length: 13 }, (_, i) => station(i)).filter(s => a.reachable & (1 << index[s])),
        plans: a.plans.slice(0, 3).map(p => ({
            path: p.route.path.slice(), missingPieces: p.missing, cost: p.cost,
        })),
    }));
}
