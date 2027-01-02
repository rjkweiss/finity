/**
 * @file Build a transferable position analysis with graph suggestions and optional Medium and Hard
 * searches.
 */

import { currentPlayer, legalMoves, type FinityGameState } from '@finity/engine';
import { defaultModel, hardSearch, type HardResult } from './ai-hard';
import { shouldRespond } from './graph/response';
import { mcts } from './ai-mcts';
import { minimax } from './ai-minimax';
import { DEFAULT_SEARCH_MS, settled } from './search/common';
import { evaluatePosition } from './search/evaluate';
import { order } from './search/policy';


/**
 * Rank the legal moves and optionally compare both built-in searches on the same position.
 *
 * @param state - Unsettled board to inspect.
 * @param compare - Whether to run Medium and Hard in addition to inference.
 * @param timeMs - Target milliseconds per search, defaulting to DEFAULT_SEARCH_MS.
 * @returns Seat estimates, actor, model, legal count, top suggestions and optional comparison.
 * @throws If the position is settled or a recommendation lies outside the legal list.
 */
export function inspectPosition(state: FinityGameState, compare = false, timeMs = DEFAULT_SEARCH_MS) {
    if (settled(state) || state.playStatus !== 'playing') throw new Error('Choose a turn before the game ended');
    const model = defaultModel();
    const e = evaluatePosition(state);
    const choices = order(e, legalMoves(state));
    const z = model.forward(e);
    const peak = Math.max(...z.values);
    const odds = z.values.map(x => Math.exp(x - peak));
    const total = odds.reduce((sum, x) => sum + x, 0);
    const seats = e.seats.map((a, i) => ({
        color: a.player.color, active: !a.player.finished, share: odds[i] / total,
        rings: a.player.count, safe: a.safeRings, base: a.player.base,
    }));
    const logits = model.score(e, choices, z);
    const ranked = choices.map((c, i) => ({ move: c.move, score: logits[i] })).sort((a, b) => b.score - a.score);
    const ranks = new Map(ranked.map((r, i) => [JSON.stringify(r.move), i + 1]));
    const options = { timeMs, seed: 42 };

    /**
     * Attach graph ranks to a search choice and its alternatives.
     *
     * @param r - Completed search result for this position.
     * @returns Serializable recommendation with statistics and tactical evidence.
     */
    const summarize = (r: HardResult) => {
        const graphRank = ranks.get(JSON.stringify(r.move));
        if (!graphRank) throw new Error('A selected action is absent from the engine list');
        return {
            move: r.move, graphRank, stats: r.stats, algorithm: r.algorithm,
            response: r.response && { ...r.response, graphRank: ranks.get(JSON.stringify(r.response.move)) },
            alternatives: r.alternatives.map(a => ({ ...a, graphRank: ranks.get(JSON.stringify(a.move)) })),
            proofReplies: r.proof?.repliesChecked, avoidedReplies: r.cover?.verified?.replies, rescue: r.rescue,
        };
    };
    const comparison = compare ? {
        medium: summarize(seats.length === 2 ? minimax(state, options) : mcts(state, options)),
        hard: summarize(hardSearch(state, options)),
    } : undefined;
    return {
        model: model.name, responder: shouldRespond(state), actor: currentPlayer(state), seats, legal: ranked.length,
        suggestions: ranked.slice(0, 3).map(c => c.move), comparison,
    };
}
export type Inspection = ReturnType<typeof inspectPosition>;
