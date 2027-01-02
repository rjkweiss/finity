/**
 * @file Classify actions and provide shared random selection and cancellation checks for player
 * agents.
 */

import type { MoveAction } from "@finity/engine";
import { MoveAbortedError, type AbortReason, type MoveContext } from "./interface";


// -------------------------------------------------------------------------
// Move Categorization
// -------------------------------------------------------------------------
export type MoveCategory =
    | 'ring'
    | 'basePost'
    | 'reverse'  // an arrow 'replaced' onto its own slot flips direction
    | 'arrow'    // a fresh arrow placement
    | 'blocker'
    | 'remove';

/**
 * Group moves for sampling and statistics.
 *
 * @param move - Engine action to classify.
 * @returns A piece category, with a separate category for reversals and a common one for removals.
 */
export function moveCategory(move: MoveAction): MoveCategory {
    if (move.type === 'remove') return 'remove';
    const add = move.pieceToAdd;
    if (!add) return 'remove';
    switch (add.type) {
        case 'ring':
            return 'ring';
        case 'basePost':
            return 'basePost';
        case 'arrow':
            // reversal is modeled as a 'replace' of an arrow by an arrow on the same slot;
            // a fresh placement is a 'place'
            return move.type === 'replace' ? 'reverse' : 'arrow';
        case 'blocker':
            return 'blocker';
        default:
            return 'remove';
    }
}

// -------------------------------------------------------------------------
// Category weights (tunable). Favor progress-making pieces (rings, base posts)
// over positional fiddling (arrows, blockers), per the design's "weighted
// random favoring rings and base posts".
// -------------------------------------------------------------------------
export type CategoryWeights = Record<MoveCategory, number>;
export const DEFAULT_CATEGORY_WEIGHTS: CategoryWeights = {
    ring: 8,
    basePost: 3,
    reverse: 2,
    arrow: 1,
    blocker: 1,
    remove: 1
}

// -------------------------------------------------------------------------
// RNG — injectable so agents/tests can be made deterministic.
// -------------------------------------------------------------------------

/**
 * Draw the next random fraction.
 *
 * @returns A number in [0, 1).
 */
export type Rng = () => number;  // returns [0, 1)

export const defaultRng: Rng = Math.random;

/**
 * Create a repeatable Mulberry32 stream.
 *
 * @param seed - Initial state coerced to an unsigned 32-bit integer.
 * @returns A stateful function that advances the sequence on every call.
 */
export function seededRng(seed: number): Rng {
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
}

/**
 * Sample by nonnegative weight, using a uniform draw if the total is zero.
 *
 * @param items - Nonempty population in sampling order.
 * @param weightOf - Per-item weight function. Negative weights count as zero.
 * @param rng - Source of fractions in [0, 1).
 * @returns One selected item.
 */
export function weightedPick<T>(items: T[], weightOf: (item: T) => number, rng: Rng): T {
    let total = 0;
    for (const it of items) total += Math.max(0, weightOf(it));
    if (total <= 0) return items[Math.floor(rng() * items.length)];
    let r = rng() * total;
    for (const it of items) {
        r -= Math.max(0, weightOf(it));
        if (r <= 0) return it;
    }

    return items[items.length - 1];
}

// -------------------------------------------------------------------------
// Abort / deadline plumbing
// -------------------------------------------------------------------------
/**
 * Check the current move's cancellation signal.
 *
 * @param ctx - Move context supplied by the orchestrator.
 * @returns No value.
 * @throws MoveAbortedError carrying the signal reason when cancelled.
 */
export function throwIfAborted(ctx: MoveContext): void {
    if (ctx.signal.aborted) {
        throw new MoveAbortedError(ctx.signal.reason as AbortReason | undefined);
    }
}
