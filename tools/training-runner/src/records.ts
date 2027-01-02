/**
 * @file Define compact episode records, standard starting positions and color-symmetric pattern
 * families.
 */

import assert from 'node:assert/strict';
import { createGame, type ArrowColor, type FinityGameState, type PlayerColor } from '@finity/engine';

export type Size = 2 | 3 | 4;
export type Outcome = 'finish' | 'forced_draw' | 'repetition' | 'cap';

/** A compact episode. Every action indexes the engine's full legal list for that exact history. */
export interface Episode {
    size: Size;
    pattern: string;
    indices: number[];
    hash: string;
    winner: number;
    reason: Outcome;
    source: string;
    policy: boolean[];
    // Exploration may play another action. The policy target is still the search recommendation.
    recommendations?: number[];
}

const colors: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];

/**
 * Validate an indicator draw and create a board in canonical color order.
 *
 * @param size - Board and seat count.
 * @param pattern - Eight black or white indicator characters.
 * @returns New game ready for replay.
 * @throws For an unsupported size or a pattern impossible under the six-of-each supply.
 */
export function start(size: Size, pattern: string) {
    assert([2, 3, 4].includes(size));
    assert(/^[bw]{8}$/.test(pattern));
    const black = pattern.split('b').length - 1;
    assert(black >= 2 && black <= 6);
    return createGame({ boardSize: size, playerColors: colors.slice(0, size) }, [...pattern] as ArrowColor[]);
}

/**
 * Encode the state at the first finish, draw, repetition or cap.
 *
 * @param s - Position at the runner's stopping point.
 * @returns Position hash, ending category and winner index, with −1 for no winner.
 */
export function outcome(s: FinityGameState) {
    const winner = s.endReason === 'repetition' ? -1 : colors.indexOf(s.winners[0]);
    const reason: Outcome = winner !== -1 ? 'finish' : s.endReason === 'repetition' ? 'repetition'
        : s.endReason === 'forced_draw' ? 'forced_draw' : 'cap';
    return { hash: s.zobristHash, reason, winner };
}

/**
 * Normalize each indicator relative to the first color.
 *
 * @param pattern - Original indicator sequence.
 * @returns Family string shared by color-complement patterns.
 */
export function family(pattern: string) {
    return [...pattern].map(c => c === pattern[0] ? 'b' : 'w').join('');
}
