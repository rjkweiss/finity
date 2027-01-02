/**
 * @file Combine graph guidance with duel minimax or multiplayer tree search and optional four-player
 * opening advice.
 */

import type { FinityGameState } from '@finity/engine';
import { minimax } from './ai-minimax';
import { mcts } from './ai-mcts';
import { SearchAgent, type AgentOptions } from './search/agent';
import type { SearchOptions, SearchResult } from './search/common';
import { GraphGuide, type GuideOptions } from './graph/guide';
import { GraphModel } from './graph/model';
import { shouldRespond, ResponseGuide, type ResponseAdvice } from './graph/response';
import checkpoint from './graph/checkpoint.json';
export type HardOptions = SearchOptions & GuideOptions & {
    /** An explicit model isolates a checkpoint from the four-player response. */
    model?: GraphModel;
};
export type HardResult = SearchResult<'minimax' | 'mcts'> & { response?: ResponseAdvice };
let deployed: GraphModel | undefined;

/**
 * Load the bundled graph checkpoint once per execution context.
 *
 * @returns Shared GraphModel used by Hard and position inspection.
 */
export function defaultModel() {
    return deployed ??= new GraphModel(checkpoint);
}

// Recheck the principal variation and reduce quiet late moves in duels.
// This narrower search uses more of the handcrafted score near the horizon.
const duelDefaults: HardOptions = {
    valueMix: .32, policyMix: .42, policyDepth: 3, width: 6, pvs: true, reductions: true, rescueLoss: true,
};

// Let the graph score newly expanded boards. The contested ring preference
// only applies to matching four-player openings. It never forces the move.
const multiplayerDefaults: HardOptions = {
    rolloutPlies: 0, verifyDefense: true, contestedReply: 'ring', recontestPair: true,
};

/**
 * Merge table-specific search settings with the caller's overrides.
 *
 * @param state - Live position in the original table topology.
 * @param options - Search limits, guide settings and optional explicit model. An explicit model
 *   disables the extra opening head.
 * @returns Chosen action, alternatives, graph counters and any opening response advice.
 */
export function hardSearch(state: FinityGameState, options: HardOptions = {}): HardResult {
    const duel = state.config.playerColors.length === 2;
    const settings = { ...(duel ? duelDefaults : multiplayerDefaults), ...options };
    const model = settings.model ?? defaultModel();
    const guide = !settings.model && shouldRespond(state)
        ? new ResponseGuide(state, model, settings)
        : new GraphGuide(model, settings);
    if (guide instanceof ResponseGuide) settings.exploration ??= guide.openingExploration;
    const result: HardResult = duel ? minimax(state, settings, guide) : mcts(state, settings, guide);
    result.stats.graph = guide.stats;
    if (guide instanceof ResponseGuide) {
        const response = guide.report(result.move);
        if (response) result.response = response;
    }
    return result;
}
export class HardAgent extends SearchAgent {
    readonly description = 'Graph neural network trained on bot games and self-play, guided by tactical search.';

    /**
     * Configure a reusable Hard player.
     *
     * @param options - Search, model and display overrides shared across turns.
     */
    constructor(private readonly options: AgentOptions<HardOptions> = {}) {
        super(options.id ?? 'ai-hard', options.label ?? 'Hard AI');
    }

    /**
     * Run the configured graph-guided search for one turn.
     *
     * @param state - Current game position.
     * @param signal - Optional signal for cancelling this search or operation.
     * @returns Hard search result including the recommended move.
     */
    protected search(state: FinityGameState, signal: AbortSignal) {
        return hardSearch(state, { ...this.options, signal });
    }
}
