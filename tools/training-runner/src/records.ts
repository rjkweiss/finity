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

export function start(size: Size, pattern: string) {
    assert([2, 3, 4].includes(size));
    assert(/^[bw]{8}$/.test(pattern));
    const black = pattern.split('b').length - 1;
    assert(black >= 2 && black <= 6);
    return createGame({ boardSize: size, playerColors: colors.slice(0, size) }, [...pattern] as ArrowColor[]);
}

export function outcome(s: FinityGameState) {
    const winner = s.endReason === 'repetition' ? -1 : colors.indexOf(s.winners[0]);
    const reason: Outcome = winner !== -1 ? 'finish' : s.endReason === 'repetition' ? 'repetition'
        : s.endReason === 'forced_draw' ? 'forced_draw' : 'cap';
    return { hash: s.zobristHash, reason, winner };
}

export function family(pattern: string) {
    return [...pattern].map(c => c === pattern[0] ? 'b' : 'w').join('');
}
