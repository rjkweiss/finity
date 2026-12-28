/**
 * Finity RL — heuristic switch H1: potential-based reward shaping from the race distance.
 *
 * The learner's reward is +1 / 0 / -1 at the end of a game and nothing before it, so a learner that never
 * stumbles on a win gets no direction. The baseline run showed exactly that: it never placed a ring, because
 * rings are about 1% of legal moves and nothing paid for them. This module adds a bonus at every step from the
 * same quantities Medium's evaluation uses (ai-minimax.ts, race()): the number of moves each side still needs
 * to finish a path (`distance`) and to finish one that would survive opposition (`objective`).
 *
 * The bonus is the potential-based form of Ng, Harada and Russell (1999):
 *
 *     bonus = gamma * phi(next) - phi(prev)        with phi = 0 at a finished game
 *
 * Added to any reward, this provably leaves the optimal policy unchanged; it only changes how fast a learner
 * finds it. gamma must be the learner's own gamma (the Python side passes it, so they cannot drift apart). A
 * game cut at the move cap is not finished, so its last position keeps its potential.
 *
 * phi is seen from the learner's side, and always from the learner's side, so the bonus telescopes over the
 * learner's move AND the reply. Medium's tempo term is left out: it flips sign with the side to move, which a
 * potential cannot do.
 *
 * Variants (the experiment's arms for H1):
 *   full          w.race*(dOpp - dMe) + w.objective*(oOpp - oMe) + w.urgency*(1/(dMe+1) - 1/(dOpp+1))
 *   race-urgency  the same without the objective term
 *   own           ignores the opponent: progress of the learner's own routes since the opening (centred on
 *                 distance 13 and objective 15, so it starts within 0.2 of zero; the offset is a constant per game)
 * Distances are capped at 15 as in Medium: its authors found an uncapped opponent term made the agent keep the
 * opponent routeless instead of finishing, which is the failure the baseline showed from the other side.
 *
 * Measured on 727 positions from Easy and Medium games (calibration in docs): the symmetric variants start every
 * game at exactly 0 (all 200 opening patterns give both players the same distance, 12 or 13), `scale` 100 puts phi
 * in about -0.7 .. +0.8 with a median change of 0.10 to 0.15 per ply, and a route computation costs about 0.1 ms.
 */

import type { FinityGameState, PlayerColor } from '@finity/engine';
import { routeSummary } from '@finity/engine';
import { RACE_WEIGHTS } from '@finity/agents';
import type { ShapingFn } from './finity-env';

export const SHAPING_VARIANTS = ['full', 'race-urgency', 'own'] as const;
export type ShapingVariant = (typeof SHAPING_VARIANTS)[number];

export interface ShapingWeights {
    race: number;
    urgency: number;
    objective: number;
}

export interface ShapingSpec {
    kind: 'race';
    variant: ShapingVariant;
    /** Divides the raw score; 100 keeps phi near [-1, 1]. */
    scale: number;
    /** The learner's discount. */
    gamma: number;
    /** Override Medium's weights for an ablation arm, e.g. { urgency: 0 }. */
    weights?: Partial<ShapingWeights>;
}

/** Same cap as ai-minimax.ts: a full rebuild from scratch is 12 to 13 moves. */
const DISTANCE_CAP = 15;
/** Distance and objective at the opening, over 200 random patterns: 12 to 13 and 13 to 15. The `own` variant is centred here. */
const START_DISTANCE = 13;
const START_OBJECTIVE = 15;

const urgency = (d: number): number => 1 / (d + 1);

/** The potential of `state` from `me`'s side. 0 for a finished game. */
export function racePotential(
    state: FinityGameState,
    me: PlayerColor,
    variant: ShapingVariant,
    scale: number,
    weights: ShapingWeights,
): number {
    if (state.playStatus !== 'playing') return 0;
    const colors = state.config.playerColors;
    if (colors.length !== 2) throw new Error('the race potential is defined for 2-player games');
    const opp = colors[0] === me ? colors[1] : colors[0];

    const mine = routeSummary(state, me, 0, true);
    const theirs = routeSummary(state, opp, 0, true);
    const dMe = Math.min(mine.distance, DISTANCE_CAP);
    const dOpp = Math.min(theirs.distance, DISTANCE_CAP);
    const oMe = Math.min(mine.objective, DISTANCE_CAP);
    const oOpp = Math.min(theirs.objective, DISTANCE_CAP);

    let raw: number;
    switch (variant) {
        case 'full':
            raw = weights.race * (dOpp - dMe) + weights.objective * (oOpp - oMe) + weights.urgency * (urgency(dMe) - urgency(dOpp));
            break;
        case 'race-urgency':
            raw = weights.race * (dOpp - dMe) + weights.urgency * (urgency(dMe) - urgency(dOpp));
            break;
        case 'own':
            raw = weights.race * (START_DISTANCE - dMe) + weights.objective * (START_OBJECTIVE - oMe)
                + weights.urgency * (urgency(dMe) - urgency(START_DISTANCE));
            break;
    }
    return raw / scale;
}

/** The environment's shaping hook for a potential: gamma * phi(next) - phi(prev), each position computed once. */
export function potentialShaping(phi: (state: FinityGameState, me: PlayerColor) => number, gamma: number): ShapingFn {
    // The position a step ends on is the position the next step starts from (the same object), so one
    // route computation per position is enough: about two per learner step instead of four.
    const cache = new WeakMap<object, number>();
    const at = (state: FinityGameState, me: PlayerColor): number => {
        let v = cache.get(state);
        if (v === undefined) {
            v = phi(state, me);
            cache.set(state, v);
        }
        return v;
    };
    return (prev, next, me) => gamma * at(next, me) - at(prev, me);
}

/** Validate a shaping spec (from the server's config) and build the hook. Throws a message naming the problem. */
export function createShaping(raw: unknown): ShapingFn {
    const s = raw as Partial<ShapingSpec> | null;
    if (!s || typeof s !== 'object') throw new Error('shaping must be an object');
    if (s.kind !== 'race') throw new Error(`unknown shaping kind "${String(s.kind)}"; the only kind is "race"`);
    if (!SHAPING_VARIANTS.includes(s.variant as ShapingVariant)) {
        throw new Error(`unknown shaping variant "${String(s.variant)}"; choose from ${SHAPING_VARIANTS.join(', ')}`);
    }
    const scale = s.scale ?? 100;
    if (typeof scale !== 'number' || !(scale > 0)) throw new Error('shaping scale must be a number above 0');
    if (typeof s.gamma !== 'number' || !(s.gamma > 0 && s.gamma <= 1)) throw new Error('shaping gamma must be a number in (0, 1]');
    const weights: ShapingWeights = { race: RACE_WEIGHTS.race, urgency: RACE_WEIGHTS.urgency, objective: RACE_WEIGHTS.objective };
    for (const [key, value] of Object.entries(s.weights ?? {})) {
        if (!(key in weights)) throw new Error(`unknown shaping weight "${key}"; choose from ${Object.keys(weights).join(', ')}`);
        if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`shaping weight "${key}" must be a number`);
        weights[key as keyof ShapingWeights] = value;
    }
    const variant = s.variant as ShapingVariant;
    return potentialShaping((state, me) => racePotential(state, me, variant, scale, weights), s.gamma);
}
