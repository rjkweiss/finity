/** @file Provide uniform and category-weighted legal players as reproducible baselines. */

import type { FinityGameState, MoveAction, PlayerColor } from "@finity/engine";
import { legalMoves } from "@finity/engine";
import type { PlayerAgent, MoveContext } from "./interface";
import { IllegalMoveError } from "./interface";
import {
    moveCategory,
    DEFAULT_CATEGORY_WEIGHTS,
    type CategoryWeights,
    weightedPick,
    defaultRng,
    type Rng,
    throwIfAborted
} from "./ai-common";

export interface RandomAgentOptions {
    // Stable identity for records; defaults to a generic id.
    id?: string;
    label?: string;
    // Category weights for the weighted policy -- ignored by the uniform policy
    weights?: CategoryWeights;
    // Injectable RNG for reproducibility. Defaults to Math.random
    rng?: Rng;
}

abstract class BaseRandomAgent implements PlayerAgent {
    readonly id: string;
    readonly label: string;
    readonly description: string;
    readonly author = 'built-in';
    readonly type = 'ai-builtin' as const;
    protected readonly rng: Rng;

    /**
     * Initialize the common random player metadata and sampler.
     *
     * @param id - Stable agent identifier.
     * @param label - Display name.
     * @param description - Short description for the UI.
     * @param rng - Random fraction generator.
     */
    constructor(id: string, label: string, description: string, rng: Rng) {
        this.id = id;
        this.label = label;
        this.description = description;
        this.rng = rng;
    }

    /**
     * Check cancellation around legal move generation and invoke the sampling strategy.
     *
     * @param color - Seat requesting a move.
     * @param state - Current game position.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of a sampled legal action.
     * @throws Rejects on cancellation or when no legal action exists.
     */
    async move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        throwIfAborted(ctx);
        const moves = legalMoves(state, color);
        if (moves.length === 0) {
            // no legal move - surface it rather than inventing one
            throw new IllegalMoveError(color, { type: 'remove' }, 'no legal moves available');
        }
        throwIfAborted(ctx);
        return this.choose(moves);
    }

    /**
     * Select one action according to the concrete random strategy.
     *
     * @param moves - Nonempty legal action list.
     * @returns One member of the supplied list.
     */
    protected abstract choose(moves: MoveAction[]): MoveAction;
}

// Uniform random over legal moves
export class RandomAgent extends BaseRandomAgent {

    /**
     * Configure a uniform random player.
     *
     * @param opts - Optional ID, label and random source.
     */
    constructor(opts: RandomAgentOptions = {}) {
        super(
            opts.id ?? 'ai-random-uniform',
            opts.label ?? 'Random (uniform)',
            'Picks a uniformly random legal move',
            opts.rng ?? defaultRng,
        );
    }

    /**
     * Sample a legal move uniformly.
     *
     * @param moves - Nonempty legal action list.
     * @returns An action selected with equal probability.
     */
    protected choose(moves: MoveAction[]): MoveAction {
        return moves[Math.floor(this.rng() * moves.length)];
    }
}

// Category-Weighted random: favors rings and base posts over arrows/blockers
export class WeightedRandomAgent extends BaseRandomAgent {
    private readonly weights: CategoryWeights;

    /**
     * Configure a player with per-category action weights.
     *
     * @param opts - Optional identity, generator and weights, defaulting to DEFAULT_CATEGORY_WEIGHTS.
     */
    constructor(opts: RandomAgentOptions = {}) {
        super(
            opts.id ?? 'ai-random-weighted',
            opts.label ?? 'Random (weighted)',
            'Picks a random legal move, weighted toward rings and base posts',
            opts.rng ?? defaultRng,
        );

        this.weights = opts.weights ?? DEFAULT_CATEGORY_WEIGHTS;
    }

    /**
     * Draw one move with its category's weight.
     *
     * @param moves - Nonempty legal action list.
     * @returns Selected action, with a uniform fallback for zero total weight.
     */
    protected choose(moves: MoveAction[]): MoveAction {
        return weightedPick(moves, (m) => this.weights[moveCategory(m)], this.rng);
    }
}
