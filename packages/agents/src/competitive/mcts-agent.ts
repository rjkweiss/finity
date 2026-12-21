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

    constructor(private readonly options: Omit<CompetitiveMctsOptions, 'signal'> = { timeMs: 1200, seed: 42 }) { }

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
