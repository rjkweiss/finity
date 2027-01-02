/**
 * @file Adapt the experimental multiplayer search for direct turns in a worker or Node.
*/

import { currentPlayer, type FinityGameState, type MoveAction, type PlayerColor } from '@finity/engine';
import { MoveAbortedError, type MoveContext, type PlayerAgent } from '../interface';
import { mcts, type CompetitiveMctsOptions } from './mcts';

// WorkerSearchAgent already owns the browser worker and its cancellation.
// Keep this adapter synchronous inside move() and safe for direct use in Node.
export class CompetitiveMctsAgent implements PlayerAgent {
    readonly id = 'ai-competitive-mcts';
    readonly type = 'ai-builtin' as const;
    readonly label = 'Competitive MCTS (3–4P)';
    readonly author = 'Finity';
    readonly description = 'Three- and four-player Monte Carlo tree search with a separate score for each seat.';

    /**
     * Set multiplayer search limits and a sampling seed.
     *
     * @param options - Search settings, defaulting to 1,200 ms and seed 42 when omitted.
     */
    constructor(private readonly options: Omit<CompetitiveMctsOptions, 'signal'> = { timeMs: 1200, seed: 42 }) { }

    /**
     * Check board size and seat before searching synchronously.
     *
     * @param color - Active color requesting a move.
     * @param state - Current game position.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the recommended action.
     * @throws Rejects a mismatched table, wrong seat or cancelled request.
     */
    async move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        const { signal } = ctx;
        if (signal.aborted) throw new MoveAbortedError(signal.reason);
        const n = state.config.playerColors.length;
        if ((n !== 3 && n !== 4) || state.config.boardSize !== n) {
            throw new RangeError('Competitive MCTS requires the three- or four-player board');
        }
        if (currentPlayer(state) !== color) throw new Error('Wrong seat requested for MCTS');
        try {
            const result = mcts(state, { ...this.options, signal });
            return result.move;
        } catch (error) {
            if (signal.aborted) throw new MoveAbortedError(signal.reason);
            throw error;
        }
    }
}
