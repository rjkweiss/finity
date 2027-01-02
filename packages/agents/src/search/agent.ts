/**
 * @file Share seat verification, cancellation handling and move extraction across the built-in
 * search players.
 */

import { currentPlayer, type FinityGameState, type MoveAction, type PlayerColor } from '@finity/engine';
import { throwIfAborted } from '../ai-common';
import type { MoveContext, PlayerAgent } from '../interface';
export type AgentOptions<T> = Omit<T, 'signal'> & { id?: string; label?: string };
/** The browser supplies the worker. The same synchronous search runs directly in Node. */
export abstract class SearchAgent implements PlayerAgent {
    readonly type = 'ai-builtin' as const;
    readonly author = 'Finity';
    abstract readonly description: string;

    /**
     * Assign a persistent agent identity and display name.
     *
     * @param id - Stable player identifier.
     * @param label - Player-facing label.
     */
    protected constructor(readonly id: string, readonly label: string) { }

    /**
     * Compute a recommendation using the concrete search implementation.
     *
     * @param state - Current game position.
     * @param signal - Optional signal for cancelling this search or operation.
     * @returns A result containing the chosen action.
     */
    protected abstract search(state: FinityGameState, signal: AbortSignal): { move: MoveAction };

    /**
     * Verify the active seat and translate cancelled searches to MoveAbortedError.
     *
     * @param color - Requested active seat.
     * @param state - Current game position.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the selected move, rejected for a wrong seat or failed search.
     */
    async move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        throwIfAborted(ctx);
        if (currentPlayer(state) !== color) throw new Error('Wrong seat requested for search');
        try {
            return this.search(state, ctx.signal).move;
        } catch (error) {
            // Convert the search clock's AbortSignal.reason to the orchestrator's error type.
            throwIfAborted(ctx);
            throw error;
        }
    }
}
