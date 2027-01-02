/**
 * @file Select a built-in player by initial seat count and difficulty, keeping the original board
 * size after a player finishes.
 */

import type { PlayerAgent } from './interface';
import { MinimaxAgent } from './ai-minimax';
import { HardAgent } from './ai-hard';
import { MCTSAgent } from './ai-mcts';
import { DEFAULT_SEARCH_MS } from './search/common';


export type Difficulty = 'easy' | 'medium' | 'hard';

/**
 * Construct a timed Easy, Medium or Hard player for a table.
 *
 * @param difficulty - Requested menu level.
 * @param playerCount - Initial seat count, including any players who later finish.
 * @param seed - Sampling seed for stochastic search, default 42.
 * @returns A duel minimax or multiplayer MCTS agent, with graph guidance for Hard.
 * @throws If the seat count is outside two through four or the difficulty is unknown.
 */
export function createBuiltinAgent(
    difficulty: Difficulty,
    playerCount: number,
    seed = 42,
): PlayerAgent {
    if (playerCount !== 2 && playerCount !== 3 && playerCount !== 4) {
        throw new RangeError('Expected two, three or four players');
    }
    if (difficulty === 'hard') return new HardAgent({ timeMs: DEFAULT_SEARCH_MS, seed });
    if (difficulty !== 'easy' && difficulty !== 'medium') throw new RangeError('Unknown difficulty');
    const easy = difficulty === 'easy';
    const options = {
        id: `ai-${difficulty}`,
        label: easy ? 'Easy AI' : 'Medium AI',
        timeMs: easy ? 300 : DEFAULT_SEARCH_MS,
    };
    if (playerCount === 2) {
        return new MinimaxAgent(easy
            ? { ...options, maxDepth: 1, extensions: 0, openingReply: false, baseSetups: false }
            : options);
    }
    return new MCTSAgent(easy
        ? { ...options, seed, iterations: 24, rolloutPlies: 0, openingStations: false }
        : { ...options, seed });
}
