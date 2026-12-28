import type { PlayerAgent } from './interface';
import { MinimaxAgent } from './ai-minimax';
import { HardAgent } from './ai-hard';
import { MCTSAgent } from './ai-mcts';
import { DEFAULT_SEARCH_MS } from './search/common';
export type Difficulty = 'easy' | 'medium' | 'hard';
/** Dispatch by initial table size. Retiring a player never changes the board topology. */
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
