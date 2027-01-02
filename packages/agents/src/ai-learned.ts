/**
 * @file Run the older two-player feed-forward policy with a legal action mask, greedy selection or
 * temperature sampling.
 */

import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { MoveAbortedError, type AbortReason, type AgentType, type MoveContext, type PlayerAgent } from './interface';
import { ENCODING_VERSION, encodeObservation, legalActions, makeLayout } from './rl-encoding';
import { logits, parsePolicy, pickGreedy, sampleLegal, type LearnedPolicy } from './learned-policy';

export interface LearnedAgentOptions {
    id?: string;
    label?: string;
    description?: string;
    /** The network, or a promise of it. */
    policy: LearnedPolicy | Promise<LearnedPolicy>;
    /** 0 (default) always plays the best move; above 0 samples, so games vary. */
    temperature?: number;
    /**
     * Provide randomness for nonzero-temperature sampling.
     *
     * @returns One draw in [0, 1).
     */
    rng?: () => number;
}

export class LearnedAgent implements PlayerAgent {
    readonly id: string;
    readonly label: string;
    readonly description: string;
    readonly author = 'Finity RL';
    readonly type: AgentType = 'ai-ml';

    private readonly policy: Promise<LearnedPolicy>;
    private readonly temperature: number;
    /**
     * Draw a random fraction for the policy sampler.
     *
     * @returns One draw in [0, 1).
     */
    private readonly rng: () => number;

    /**
     * Store a loaded or pending policy and configure how its logits are used.
     *
     * @param opts - Policy, display metadata, random source and temperature. Zero selects greedily.
     */
    constructor(opts: LearnedAgentOptions) {
        this.id = opts.id ?? 'ai-learned';
        this.label = opts.label ?? 'Hard (learned)';
        this.description = opts.description ?? 'Policy network trained with reinforcement learning (PPO); no search.';
        this.policy = Promise.resolve(opts.policy);
        this.temperature = opts.temperature ?? 0;
        this.rng = opts.rng ?? Math.random;
    }

    /**
     * Begin loading policy weights and defer any load failure to the move request.
     *
     * @param url - Location of the exported weights.
     * @param opts - Optional fetch implementation and agent settings.
     * @returns An agent whose policy promise resolves after JSON decoding.
     */
    static fromUrl(url: string, opts: Omit<LearnedAgentOptions, 'policy'> & { fetchFn?: typeof fetch } = {}): LearnedAgent {
        const doFetch = opts.fetchFn ?? fetch;
        const policy = doFetch(url).then(async (response) => {
            if (!response.ok) throw new Error(`could not load the learned policy from ${url}: HTTP ${response.status}`);
            return parsePolicy(await response.json());
        });
        policy.catch(() => undefined); // reported when move() awaits it, not as an unhandled rejection
        return new LearnedAgent({ ...opts, policy });
    }

    /**
     * Wait for matching weights, encode the duel and choose among legal actions.
     *
     * @param color - Seat whose observation and action mask to use.
     * @param state - Current two-player position.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the selected engine action.
     * @throws Rejects on loading failure, cancellation, incompatible encoding or a non-duel board.
     */
    async move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        const policy = await this.policy;
        if (ctx.signal.aborted) throw new MoveAbortedError(ctx.signal.reason as AbortReason | undefined);
        if (state.config.playerColors.length !== 2) throw new Error('the learned agent plays 2-player games only');

        const layout = makeLayout(2);
        if (policy.encodingVersion !== ENCODING_VERSION || policy.obsDim !== layout.obsDim || policy.actionCount !== layout.actionCount) {
            throw new Error(
                `the learned policy was trained on a different board encoding (version ${policy.encodingVersion}, ` +
                `${policy.obsDim} inputs, ${policy.actionCount} actions; this build is version ${ENCODING_VERSION}, ` +
                `${layout.obsDim} inputs, ${layout.actionCount} actions). Retrain or re-export it.`,
            );
        }

        const { indices, byIndex } = legalActions(layout, state, color);
        const out = logits(policy, encodeObservation(state, color, layout, { maxMoves: policy.maxMoves }));
        const chosen = this.temperature > 0 ? sampleLegal(out, indices, this.temperature, this.rng) : pickGreedy(out, indices);
        return byIndex.get(chosen)!;
    }
}
