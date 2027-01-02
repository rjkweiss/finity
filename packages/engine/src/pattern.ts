/**
 * @file Generate an eight-arrow pattern by drawing without replacement from six black and six white
 * indicators.
 */

import type { ArrowColor } from './types';

/** Cones in the bag: six of each colour. */
export const PATTERN_POOL: readonly ArrowColor[] = ['b', 'b', 'b', 'b', 'b', 'b', 'w', 'w', 'w', 'w', 'w', 'w'];

/** Cones drawn for a path. */
export const PATTERN_LENGTH = 8;

/**
 * Sample the shared indicator pool in traversal order.
 *
 * @param rng - Random samples in [0, 1). Pass a seeded generator for reproducible games.
 * @returns Eight arrow colors, with two to six of each color.
 */
export function generatePathPattern(rng: () => number = Math.random): ArrowColor[] {
    const pool = [...PATTERN_POOL];
    const out: ArrowColor[] = [];
    for (let i = 0; i < PATTERN_LENGTH; i++) {
        const j = Math.floor(rng() * pool.length);
        out.push(pool.splice(j, 1)[0]);
    }

    return out;
}
