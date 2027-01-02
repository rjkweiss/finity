/**
 * @file Build optional potential-based rewards from duel route estimates for the reinforcement
 * learning environment.
 *
 * Use the learner’s discount in gamma * phi(next) - phi(previous). Finished states have zero
 * potential. Move-cap cuts retain the last potential for bootstrapping.
 */

import type { FinityGameState, PlayerColor } from '@finity/engine';
import { routeSummary } from '@finity/engine';
import type { ShapingFn } from './finity-env';

export const SHAPING_VARIANTS = ['full', 'race-urgency', 'own'] as const;
export type ShapingVariant = (typeof SHAPING_VARIANTS)[number];

export interface ShapingWeights {
    race: number;
    urgency: number;
    objective: number;
}

// Preserve the original training reward from commit 7113832.
export const RACE_WEIGHTS: Readonly<ShapingWeights> = { race: 10, urgency: 30, objective: 4 };
export interface ShapingSpec {
    kind: 'race';
    variant: ShapingVariant;
    /** Divides the raw score; 100 keeps phi near [-1, 1]. */
    scale: number;
    /** The learner's discount. */
    gamma: number;
    /** Override the legacy weights for an ablation arm, e.g. { urgency: 0 }. */
    weights?: Partial<ShapingWeights>;
}

/** Same cap as the original race evaluator: a full rebuild from scratch is 12 to 13 moves. */
const DISTANCE_CAP = 15;
/** Distance and objective at the opening, over 200 random patterns: 12 to 13 and 13 to 15. The `own` variant is centred here. */
const START_DISTANCE = 13;
const START_OBJECTIVE = 15;

/**
 * Increase the reward signal near a finish.
 *
 * @param d - Estimated remaining distance.
 * @returns Reciprocal of one plus the distance.
 */
const urgency = (d: number): number => 1 / (d + 1);

/**
 * Compare the learner's route estimates with a baseline or the opponent.
 *
 * @param state - Current game position.
 * @param me - Learner's seat.
 * @param variant - Choice of full, race-urgency or own features.
 * @param scale - Positive normalization divisor.
 * @param weights - Race, urgency and objective coefficients.
 * @returns Scaled potential, zero for a finished game.
 * @throws If a live position has more or fewer than two seats.
 */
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

/**
 * Cache potential by position identity for a fixed learner and compute discounted changes.
 *
 * @param phi - Potential for a position and learner.
 * @param gamma - Learner discount factor.
 * @returns Shaping function returning gamma times the next potential minus the previous one.
 */
export function potentialShaping(phi: (state: FinityGameState, me: PlayerColor) => number, gamma: number): ShapingFn {
    // The position a step ends on is the position the next step starts from (the same object), so one
    // route computation per position is enough: about two per learner step instead of four.
    const cache = new WeakMap<object, number>();

    /**
     * Evaluate a state once for this learner.
     *
     * @param state - Position whose identity keys the cache.
     * @param me - Learner associated with this state.
     * @returns Cached or newly computed potential.
     */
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

/**
 * Validate a race reward specification and fill omitted defaults.
 *
 * @param raw - Decoded shaping configuration.
 * @returns Configured reward hook for the environment.
 * @throws For an unsupported kind, variant, scale, discount or weight.
 */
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
    const weights: ShapingWeights = { ...RACE_WEIGHTS };
    for (const [key, value] of Object.entries(s.weights ?? {})) {
        if (!(key in weights)) throw new Error(`unknown shaping weight "${key}"; choose from ${Object.keys(weights).join(', ')}`);
        if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`shaping weight "${key}" must be a number`);
        weights[key as keyof ShapingWeights] = value;
    }
    const variant = s.variant as ShapingVariant;
    return potentialShaping((state, me) => racePotential(state, me, variant, scale, weights), s.gamma);
}
