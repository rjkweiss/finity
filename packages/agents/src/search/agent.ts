import { currentPlayer, type FinityGameState, type MoveAction, type PlayerColor } from '@finity/engine';
import { throwIfAborted } from '../ai-common';
import type { MoveContext, PlayerAgent } from '../interface';
export type AgentOptions<T> = Omit<T, 'signal'> & { id?: string; label?: string };
/** The browser supplies the worker. The same synchronous search runs directly in Node. */
export abstract class SearchAgent implements PlayerAgent {
    readonly type = 'ai-builtin' as const;
    readonly author = 'Finity';
    abstract readonly description: string;
    protected constructor(readonly id: string, readonly label: string) { }
    protected abstract search(state: FinityGameState, signal: AbortSignal): { move: MoveAction };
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
