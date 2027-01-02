/**
 * @file Adapt the experimental two-player minimax implementation to the player interface for direct
 * use.
 */

import { currentPlayer, type FinityGameState, type MoveAction, type PlayerColor } from '@finity/engine';
import { MoveAbortedError, type MoveContext, type PlayerAgent } from '../interface';
import { minimax } from './minimax';
import type { SearchOptions } from './common';

// WorkerSearchAgent already owns the browser worker and its cancellation.
// Keep this adapter synchronous inside move() and safe for direct use in Node.
export class CompetitiveMinimaxAgent implements PlayerAgent {
    readonly id = 'ai-competitive';
    readonly type = 'ai-builtin' as const;
    readonly label = 'Competitive minimax (2P)';
    readonly author = 'Finity';
    readonly description = 'Two-player alpha-beta with path planning and verified tactical finishes.';

    /**
     * Set the experimental duel player's search options.
     *
     * @param options - Limits and evaluation settings. Omitting the argument selects a 1,200 ms
     *   budget.
     */
    constructor(private readonly options: Omit<SearchOptions, 'signal'> = { timeMs: 1200 }) { }

    /**
     * Validate the active duel seat and run the experimental minimax search.
     *
     * @param color - Requested active seat.
     * @param state - Current duel position.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the chosen engine action.
     * @throws Rejects a wrong seat, mismatched topology or cancelled turn.
     */
    async move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        const { signal } = ctx;
        if (signal.aborted) throw new MoveAbortedError(signal.reason);
        if (state.config.playerColors.length !== 2 || state.config.boardSize !== 2) {
            throw new RangeError('Competitive minimax requires the two-player board');
        }
        if (currentPlayer(state) !== color) throw new Error('Wrong seat requested for minimax');
        try {
            const result = minimax(state, { ...this.options, signal });
            return result.move;
        } catch (error) {
            if (signal.aborted) throw new MoveAbortedError(signal.reason);
            throw error;
        }
    }
}
