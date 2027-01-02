/**
 * @file Assign move priorities from route demand, threats and interference, and confirm immediate
 * wins with the engine.
 */

import {
    applyMove, getSlotInterferences, legalMoves, SLOT_TO_STATIONS, STATION_SLOTS,
} from '@finity/engine';
import type { FinityGameState, MoveAction } from '@finity/engine';
import type { Assessment, Evaluation } from './evaluate';
import { index, kind, station } from './routes';
export interface Choice {
    move: MoveAction;
    priority: number;
    /** Optional log prior relative to the best static-order candidate after network scoring. */
    policy?: number;
    /** Distinct strategic move. Different channels can carry the same arrow. */
    group: number;
    /** True for potential one-play completions. Always verify against applyMove. */
    finish: boolean;
    /** Potentially detaches a stack. */
    cut: number;
}
interface Interest {
    use: Float32Array;
    needRing: Float32Array;
    reserve: Float32Array;
}

/**
 * Weight route requirements by their cost relative to the cheapest plan.
 *
 * @param e - Evaluation of the current position.
 * @param a - Seat whose plans supply the weights.
 * @returns Normalized crossing usage, ring needs and channel demand.
 */
function interests(e: Evaluation, a: Assessment): Interest {
    const use = new Float32Array(96);
    const needRing = new Float32Array(13);
    const reserve = new Float32Array(24);
    const p = a.player;
    let mass = 0;
    for (const { route, cost } of a.plans) {
        const weight = Math.exp(1.55 * (a.plans[0].cost - cost));
        mass += weight;
        for (const k of route.kinds) use[k] += weight;
        let needs = (route.r1 & ~p.r1) | (route.r2 & ~p.r2) | (route.r3 & ~p.r3);
        while (needs) {
            needRing[31 - Math.clz32(needs & -needs)] += weight;
            needs &= needs - 1;
        }
        for (const entry of route.links) {
            const pair = entry >>> 4;
            const slack = e.position.free[pair] - e.position.added[entry];
            if (e.position.added[entry]) reserve[pair] += weight * (slack === 0 ? 1.5 : slack === 1 ? 0.4 : 0.12);
        }
    }
    for (const feat of [use, needRing, reserve]) {
        for (let i = 0; i < feat.length; i++) feat[i] /= mass || 1;
    }
    return { use, needRing, reserve };
}

/**
 * Inspect the precomputed finish masks.
 *
 * @param a - Seat assessment to screen.
 * @returns True if a base, ring or arrow could complete a route.
 */
export function canFinish(a: Assessment): boolean {
    return !!a.finishBases || !!a.finishRings || a.finishArrows.includes(1);
}

/**
 * Test a proposed placement against the player's finish masks.
 *
 * @param a - Seat assessment.
 * @param m - Legal move to screen.
 * @returns True for a potential finish requiring engine verification.
 */
export function candidateWin(a: Assessment, m: MoveAction): boolean {
    const x = m.pieceToAdd;
    if (x?.type === 'ring') return !!(a.finishRings & (1 << index[m.station!]));
    if (x?.type === 'arrow') return !!a.finishArrows[kind(x.fromStation, x.toStation, x.color)];
    return x?.type === 'basePost' && !!(a.finishBases & (1 << index[x.toStation]));
}

/**
 * Check who earned the first new place, excluding repetition endings.
 *
 * @param before - Pre-move state.
 * @param after - Result returned by applyMove.
 * @returns True if the acting player secured that place.
 */
export function winsNext(before: FinityGameState, after: FinityGameState) {
    // The engine can void a position after appending a multiplayer finish.
    return after.endReason !== 'repetition' &&
        after.winners[before.winners.length] === before.config.playerColors[before.turnIndex];
}

/**
 * Verify plausible winning actions in candidate order.
 *
 * @param e - Evaluation of the current position.
 * @param moves - Optional legal list, generated on demand when omitted.
 * @param check - Budget check that can interrupt the search.
 * @returns First verified next-place win, or undefined if none is found.
 */
export function findWin(e: Evaluation, moves?: MoveAction[], check?: () => void): MoveAction | undefined {
    const s = e.position.state;
    const a = e.seats[s.turnIndex];
    if (!a || !canFinish(a)) return;
    // The engine caches every path, supported or not, by state object.
    // Query on a temporary view to keep those lists off long-lived tree nodes.
    for (const move of moves ?? legalMoves({ ...s })) {
        if (!candidateWin(a, move)) continue;
        check?.();
        if (winsNext(s, applyMove(s, move))) return move;
    }
}

/**
 * Compute priors for legal actions without constructing every child.
 *
 * @param e - Evaluation of the current position.
 * @param moves - Candidate legal moves, defaulting to the full engine list.
 * @returns Scored choices in priority order.
 */
export function order(e: Evaluation, moves?: MoveAction[]): Choice[] {
    const { state: s, present, free, arrowCount, controller } = e.position;
    const me = e.seats[s.turnIndex];
    const others = e.seats.filter(a => !a.player.finished && a !== me);
    const lead = Math.max(...others.map(a => a.value));
    const myColor = me.player.color;
    const own = interests(e, me);
    const gain = new Float32Array(96);
    const pairBonus = new Float32Array(96);
    const loss = new Float32Array(96);
    const cut = new Int8Array(96);
    const denial = new Float32Array(24);
    const contest = new Float32Array(13);
    const danger = new Float32Array(13);
    const urgent = new Uint8Array(24);
    for (let pair = 0; pair < 24; pair++) denial[pair] = -0.85 * own.reserve[pair];
    for (let k = 0; k < 96; k++) {
        const rev = k ^ 1;
        const step = me.extend[k];
        const anchor = present[rev] && (me.extend[rev] || me.dependent[rev]);
        gain[k] = 1.65 * own.use[k] + (step ? 1.3 + 0.08 * step : 0);
        pairBonus[k] = anchor ? 4.1 + 1.65 * me.dependent[rev] : 0.44 * present[rev] * own.use[rev];
        loss[k] = -1.7 * own.use[k] - 3.9 * me.dependent[k] - 0.6 * Number(me.extend[k] > 0);
    }
    for (const a of others) {
        const interest = interests(e, a);
        const factor = others.length === 1 ? 1 : 0.36 + 0.58 * Math.exp((a.value - lead) / 3.2);
        // A second adversary can also answer the threat. In multiplayer leave
        // that decision to simulation and the root's immediate-concession test.
        const threats = others.length === 1 && canFinish(a) && a.finishSupport;
        for (let k = 0; k < 96; k++) {
            const pair = k >>> 2;
            const rev = k ^ 1;
            const enemyAnchor = present[rev] && (a.extend[rev] || a.dependent[rev]);
            const linked = a.dependent[k];
            const hot = a.finishArrows[k];
            if (hot) urgent[pair] = 1;
            gain[k] -= factor * (1.2 * interest.use[k] + (a.extend[k] ? 0.55 : 0) + 100 * hot);
            if (enemyAnchor) pairBonus[k] -= factor * (2.3 + 1.55 * a.dependent[rev]);
            const breaksFinish = threats && threats[k];
            loss[k] += factor * ((breaksFinish ? 13 : 0) + 1.6 * interest.use[k] + 3.8 * linked
                + (a.extend[k] && (!a.extend[rev] || !free[pair]) ? 0.33 : 0));
            cut[k] += linked;
            if (enemyAnchor && free[pair] === 1) denial[pair] += 1.6 * factor;
        }
        for (let pair = 0; pair < 24; pair++) denial[pair] += factor * interest.reserve[pair];
        for (let i = 1; i < 13; i++) {
            contest[i] += factor * (0.45 * interest.needRing[i] + 0.6 * a.player.rings[i]);
            if (a.finishRings & (1 << i)) danger[i] = 1;
        }
    }

    /**
     * Price denial of a channel, including urgent last-slot demand.
     *
     * @param slot - Board slot ID.
     * @returns Denial score for the station pair.
     */
    const channel = (slot: number) => {
        const pair = Math.floor(slot / 3);
        return denial[pair] + (urgent[pair] && free[pair] === 1 ? 4 : 0);
    };

    /**
     * Sum denial scores for open channels that this slot would block.
     *
     * @param slot - Proposed placement slot ID.
     * @returns Total value of adjacent interference.
     */
    function interference(slot: number) {
        let score = 0;
        for (const id of getSlotInterferences(slot)) {
            const st = s.board.slots[id];
            if (!st.contains && !st.blocked) score += channel(id);
        }
        return score;
    }

    /**
     * Score early blocking pressure on opposing bases or controlled stations.
     *
     * @param slot - Source or destination slot of a blocker.
     * @returns Blocker preference, zero on ineligible channels.
     */
    function pressure(slot: number) {
        if (arrowCount >= 20 || s.board.slots[slot].blocked) return 0;
        const pair = Math.floor(slot / 3);
        const ends = SLOT_TO_STATIONS[slot];
        if (ends.includes('C')) return 0;
        const a = others[0];
        const anchor = ends.includes(a.player.base);
        const controlled = ends.some(x => a.player.control & (1 << index[x]));
        const mine = ends.some(x => me.player.control & (1 << index[x]));
        if ((!anchor && !controlled) || mine) return 0;
        return (anchor ? 2.68 : 1.09) * (free[pair] === 1 ? 1 : 0.73);
    }
    const out: Choice[] = [];
    for (const move of moves ?? legalMoves({ ...s })) {
        const add = move.pieceToAdd;
        const take = move.pieceToRemove;
        let priority = 0, group = 0, captures = 0;
        const finish = candidateWin(me, move);
        if (take?.type === 'arrow') {
            const k = kind(take.fromStation, take.toStation, take.color);
            captures = cut[k];
            priority += loss[k];
            if (!add) {
                priority -= channel(take.slotId) + interference(take.slotId);
                group = 100 + k;
            }
        }
        if (add?.type === 'arrow') {
            const k = kind(add.fromStation, add.toStation, add.color);
            group = k + (take ? 200 : 0);
            priority += gain[k];
            if (!take) {
                // A reversal consumes its counter-arrow, so only placements can form pairs.
                priority += pairBonus[k] + channel(add.slotId) + interference(add.slotId);
                // A correctly oriented arrow satisfies its own demand, despite using the slot.
                priority += 0.9 * own.use[k] * own.reserve[k >>> 2];
                if (add.slotId % 3 !== 1) priority += 0.06;
            }
            if (controller[index[add.toStation]] === myColor && add.toStation !== 'C') priority += 0.06;
        } else if (add?.type === 'ring') {
            const n = index[move.station!];
            group = 300 + n;
            priority = 1.35 + 2.15 * own.needRing[n] + (!controller[n] ? 0.63 : 0)
                + contest[n] * 0.3 + danger[n] * 3;
            if (!me.player.rings[n] && e.position.occupied[n] < 3) priority += 0.23;
            if (me.worstCut && me.safeRings === 0) priority -= 0.85;
            if (me.player.count === 0 && !me.secureExits) priority -= 1.2;
        } else if (add?.type === 'basePost') {
            const n = index[add.toStation];
            group = 320 + n;
            priority = 0.52 + contest[n] + 0.43 * me.player.rings[n] + 0.18 * me.player.rings[index[me.player.base]];
            for (const to of Object.keys(STATION_SLOTS[add.toStation]) as (keyof typeof STATION_SLOTS)[]) {
                if (to === 'C' || !s.board.stations[to]) continue;
                const k = kind(station(n), to, s.pathPattern[0]);
                if (present[k]) priority += 0.42 + present[k ^ 1] * 0.63 + me.player.rings[index[to]] * 0.22;
            }
        } else if (add?.type === 'blocker') {
            const source = take!.slotId;
            const pair = Math.floor(add.slotId / 3);
            group = 340 + pair;
            const open = s.board.slots[add.slotId].blocked ? 0 : channel(add.slotId);
            const release = s.board.slots[source].blocked ? 0 : channel(source);
            priority = (open - release) * (arrowCount < 20 ? 1.12 : 0.7) - 0.09;
            if (e.position.basePressure) priority = priority + pressure(add.slotId) - 0.8 * pressure(source);
        } else if (take?.type === 'blocker') {
            group = 380 + take.slotId;
            priority = -1.4 * channel(take.slotId) + 0.18;
        }
        if (finish) priority += 1000;
        out.push({ move, priority, group, finish, cut: captures });
    }
    out.sort((a, b) => b.priority - a.priority);
    // Retain every legal action for full-width search and progressive widening.
    // Sample distinct ideas before spending the search on equivalent channels.
    const seen = new Set<number>();
    const first: Choice[] = [], rest: Choice[] = [];
    for (const choice of out) {
        (seen.has(choice.group) ? rest : first).push(choice);
        seen.add(choice.group);
    }
    return first.concat(rest);
}
