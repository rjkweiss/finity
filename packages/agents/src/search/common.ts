/**
 * @file Coordinate search budgets, transposition reuse, legal fallbacks and lazy child expansion for
 * the built-in players.
 */

import { applyMove, DEFAULT_REPETITION_LIMIT, isGameOver, legalMoves } from '@finity/engine';
import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { DEFAULT_WEIGHTS, evaluatePosition, type Evaluation, type Weights } from './evaluate';
import { canFinish, findWin, order, type Choice } from './policy';
import { DEFAULT_BASE_PRESSURE } from './position';
import type { FinishCheck } from './proof';
export interface SearchOptions {
    /** Soft wall-clock budget. Omit for fixed-work tests with maxNodes, maxDepth or iterations. */
    timeMs?: number;
    signal?: AbortSignal;
    weights?: Partial<Weights>;
    /** Minimax. 0 includes all legal moves, otherwise a selective search. */
    width?: number;
    rootWidth?: number;
    maxDepth?: number;
    maxNodes?: number;
    /** Minimax. Probe alternatives with a narrow window before searching them in full. */
    pvs?: boolean;
    /** Reduce quiet late alternatives. Verify any improvement at the original depth. */
    reductions?: boolean;
    /** Use the tested reply to an opening from N to NE or NW in selective minimax. */
    openingReply?: boolean;
    /** Consider closing channels near the other base early in two-player games. */
    basePressure?: boolean;
    /** Check for a guaranteed next-turn finish from another base beyond the root shortlist. */
    baseSetups?: boolean;
    /** Extra plies for unstable leaves. */
    extensions?: number;
    /** MCTS only. Favor early access to N and S when all four players are active. */
    openingStations?: boolean;
    /** Four-player second round when both neighbors opened toward the same station. */
    contestedReply?: 'ring' | 'cut' | 'outside';
    /** Revisit a shared station on turn four after both approaches become paired. */
    recontestPair?: boolean;
    /** Optional three-player experiment. Contest SE from the second seat after an inner opening. */
    secondSeatReply?: boolean;
    /** MCTS. Preserve later places if even the best defense concedes the next finish. */
    avoidVoids?: boolean;
    /** MCTS. Prefer a visited root action that also covers later seats' apparent finishes. */
    coverThreats?: boolean;
    /** MCTS. Verify that every intervening reply concedes before changing the leader. */
    verifyDefense?: boolean;
    /** Optional MCTS experiment. Reorder up to ten replies using the responding seat's utility. */
    scoreReplies?: boolean;
    iterations?: number;
    seed?: number;
    /** MCTS coefficient in 3 + floor(rootWidening * sqrt(visits)). Defaults to 1.35. */
    rootWidening?: number;
    /** MCTS coefficient below the root in 1 + floor(replyWidening * visits^0.44). Defaults to 1.2. */
    replyWidening?: number;
    /** MCTS exploration bonus multiplier. Defaults to 1.05. */
    exploration?: number;
    rolloutPlies?: number;
}
// Hard supplies learned priors and position scores to the same two search implementations.
export interface SearchGuide {
    /**
     * Apply the guide's preferences to the current ordering.
     *
     * @param e - Evaluation of the current position.
     * @param choices - Legal choices with handcrafted priorities.
     * @param ply - Half-moves from the root.
     * @returns Choices in proposed exploration order.
     */
    order(e: Evaluation, choices: Choice[], ply: number): Choice[];

    /**
     * Adjust a two-player evaluation for the root seat.
     *
     * @param e - Evaluation of the current position.
     * @param hero - Root seat index.
     * @param base - Unguided score difference.
     * @returns Guided estimate of the root player's lead.
     */
    advantage(e: Evaluation, hero: number, base: number): number;

    /**
     * Adjust one player's multiplayer race estimate.
     *
     * @param e - Evaluation of the current position.
     * @param seat - Seat index in original play order.
     * @param base - Heuristic strength with any turn bonus.
     * @returns Guided strength for this seat.
     */
    strength(e: Evaluation, seat: number, base: number): number;
    /** A specific root opening already earned a prior. Avoid counting a second station preference. */
    readonly skipStationPrior?: boolean;
    readonly threatCost: number;
    readonly rescueLoss?: boolean;

    /**
     * Price a repeated attempt using the positions on both sides of a move.
     *
     * @param before - Evaluation before the action.
     * @param after - Evaluation of the resulting position.
     * @param choice - Action and priority under consideration.
     * @returns Guide adjustment for the candidate.
     */
    retry(before: Evaluation, after: Evaluation, choice: Choice): number;
}
type Algorithm = 'minimax' | 'mcts';
export interface SearchResult<A extends Algorithm = 'minimax'> {
    algorithm: A;
    move: MoveAction;
    line: MoveAction[];
    /** A minimax evaluation or an MCTS utility, depending on the algorithm. */
    score: number;
    /** Present when the root proved a win against every legal reply. */
    proof?: FinishCheck;
    /** Every defense loses after the opponent plays this attack against the previous leader.
     *  The replacement completed its depth-two search. It is not a proven draw or win. */
    rescue?: { original: MoveAction; attack: MoveAction; replies: number };
    /** The original MCTS leader and the threats behind a defensive override. */
    cover?: {
        original: MoveAction; threats: PlayerColor[]; rank: number;
        /** Every reply to the original concedes. The replacement permits this reply. */
        verified?: { replies: number; awards: number; witness: MoveAction };
    };
    stats: {
        graph?: { model: string; evaluations: number; policies: number; candidates: number };
        elapsedMs: number;
        depth: number;
        nodes: number;
        iterations: number;
        cutoffs: number;
        /** Principal variation search counts when enabled in minimax. */
        reductions?: { probes: number; fullSearches: number };
        pvs?: { probes: number; fullSearches: number };
        cacheHits: number;
        transpositions: number;
        legalMoves: number;
        /** MCTS root actions with at least one completed simulation. */
        rootMovesVisited?: number;
        /** MCTS root actions with at least two completed simulations. */
        rootMovesRevisited?: number;
        stop: 'win' | 'proven' | 'opening' | 'time' | 'nodes' | 'depth' | 'iterations' | 'forced';
    };
    /** Root candidates. Scores on cutoff lines can be bounds in minimax. */
    alternatives: { move: MoveAction; score: number; visits?: number; bound?: 'exact' | 'upper' }[];
}
export const DEFAULT_SEARCH_MS = 1200;
export const STOP = Symbol('budget exhausted');

/**
 * Validate a numeric search parameter.
 *
 * @param name - Parameter label for errors.
 * @param value - Number to check.
 * @param min - Inclusive lower bound.
 * @param max - Inclusive upper bound.
 * @param integer - Whether to require an integer, true by default.
 * @returns Validated input value.
 * @throws RangeError for a nonfinite or out-of-bounds value or a forbidden fraction.
 */
export function checkRange(name: string, value: number, min: number, max: number, integer = true) {
    if (!Number.isFinite(value) || (integer && !Number.isInteger(value)) || value < min || value > max) {
        throw new RangeError(`Invalid ${name}: ${value}`);
    }
    return value;
}
export class Budget<A extends Algorithm = Algorithm> {
    readonly basePressure: boolean;
    readonly start = performance.now();
    readonly deadline: number;
    readonly weights: Weights;
    readonly result: SearchResult<A>;
    readonly signal?: AbortSignal;
    readonly maxNodes: number;
    private readonly positions = new Map<string, Evaluation>();

    /**
     * Start a search, validate its limits and save the first legal move as a fallback.
     *
     * @param root - Live position with at least two active seats.
     * @param algorithm - Search family governing budget defaults.
     * @param o - Time, work, cancellation and heuristic settings.
     * @param guide - Optional policy and value adjustments.
     * @throws If the signal has fired, a limit is invalid or the root lacks a playable turn.
     */
    constructor(readonly root: FinityGameState, algorithm: A, o: SearchOptions, readonly guide?: SearchGuide) {
        this.basePressure = o.basePressure ?? DEFAULT_BASE_PRESSURE;
        this.signal = o.signal;
        this.signal?.throwIfAborted();
        const fixed = algorithm === 'minimax' ? o.maxDepth != null || o.maxNodes != null : o.iterations != null;
        const ms = o.timeMs ?? (fixed ? Infinity : DEFAULT_SEARCH_MS);
        if (o.timeMs != null) checkRange('timeMs', ms, 0, Number.MAX_SAFE_INTEGER, false);
        this.deadline = this.start + ms;
        this.maxNodes = algorithm === 'minimax' && o.maxNodes != null
            ? checkRange('maxNodes', o.maxNodes, 0, Number.MAX_SAFE_INTEGER) : Infinity;
        this.weights = { ...DEFAULT_WEIGHTS, ...o.weights };
        for (const [k, v] of Object.entries(this.weights)) checkRange(k, v, 0, 100, false);
        if (isGameOver(root) || root.playStatus !== 'playing' || root.turnIndex < 0 ||
            !root.config.playerColors[root.turnIndex] || root.pathPattern.length !== 8) {
            throw new Error('Expected a live Finity turn and an eight-indicator pattern');
        }
        if (root.config.playerColors.filter(c => !root.defaulted.includes(c) && !root.winners.includes(c)).length < 2
            || root.winners.includes(root.config.playerColors[root.turnIndex])
            || root.defaulted.includes(root.config.playerColors[root.turnIndex])) {
            throw new Error('A search turn needs a continuing player and at least one opponent');
        }
        const moves = legalMoves(root);
        if (!moves.length) throw new Error('Engine returned no legal move');
        this.moves = moves;
        this.result = {
            algorithm, move: moves[0], line: [moves[0]], score: 0, alternatives: [],
            stats: {
                depth: 0, elapsedMs: 0, nodes: 0, iterations: 0, cutoffs: 0, cacheHits: 0, transpositions: 0,
                legalMoves: moves.length, stop: 'forced',
            },
        };
    }
    readonly moves: MoveAction[];

    /**
     * Poll cancellation and the elapsed time budget.
     *
     * @returns No value.
     * @throws The abort reason or STOP when time has expired.
     */
    check = () => {
        this.signal?.throwIfAborted();
        if (performance.now() >= this.deadline) {
            this.result.stats.stop = 'time';
            throw STOP;
        }
    };

    /**
     * Cache board features by hash and winners within this search. Keep history, draw counters, legal
     * moves and bounds out of the cache.
     *
     * @param state - Position with the root's pattern, weights and defaulted seats.
     * @returns Seat assessments bound to the supplied state.
     */
    evaluate(state: FinityGameState): Evaluation {
        const key = state.zobristHash + '/' + state.winners.join(',');
        const hit = this.positions.get(key);
        if (hit) {
            this.result.stats.transpositions++;
            return { ...hit, position: { ...hit.position, state } };
        }
        const evaluation = evaluatePosition(state, this.weights, this.basePressure);
        if (this.positions.size >= 2048) this.positions.clear();
        this.positions.set(key, evaluation);
        return evaluation;
    }

    /**
     * Consume a node after checking time and work limits.
     *
     * @returns No value.
     * @throws The abort reason or STOP on budget exhaustion.
     */
    count() {
        this.check();
        if (this.result.stats.nodes >= this.maxNodes) {
            this.result.stats.stop = 'nodes';
            throw STOP;
        }
        this.result.stats.nodes++;
    }

    /**
     * Record the elapsed wall time in milliseconds.
     *
     * @returns Current recommendation and statistics.
     */
    finish() {
        this.result.stats.elapsedMs = performance.now() - this.start;
        return this.result;
    }

    /**
     * Replace the recommendation and reset the line to one action.
     *
     * @param move - New root move.
     * @param score - Score to store, default zero.
     * @returns No value.
     */
    select(move: MoveAction, score = 0) {
        this.result.move = move;
        this.result.score = score;
        this.result.line = [move];
    }

    /**
     * Check for an immediate win and initialize the root move order.
     *
     * @param winScore - Score assigned to an immediate win.
     * @returns Evaluation and ordered options, or undefined when a winning or forced choice is
     *   already set.
     */
    prepare(winScore: number) {
        this.check();
        const e = evaluatePosition(this.root, this.weights, this.basePressure);
        const win = findWin(e, this.moves, this.check);
        if (win) {
            this.select(win, winScore);
            this.result.stats.stop = 'win';
            this.result.stats.depth = 1;
            return;
        }
        const sorted = order(e, this.moves);
        const choices = this.guide?.order(e, sorted, 0) ?? sorted;
        this.select(choices[0].move);
        if (choices.length === 1) return;
        return { e, choices };
    }
}

/**
 * Check whether play has ended or fewer than two seats can continue.
 *
 * @param s - Position including winners and forfeits.
 * @returns True if the search should stop expanding this state.
 */
export function settled(s: FinityGameState) {
    return isGameOver(s) || s.winners.length + s.defaulted.length >= s.config.playerColors.length - 1;
}

/**
 * Compare recorded position counts with the configured repetition limit.
 *
 * @param s - Position with occurrence counts and the game's limit.
 * @returns True if a single recurrence could trigger a void.
 */
export function repetitionRisk(s: FinityGameState) {
    const limit = s.config.repetitionLimit ?? DEFAULT_REPETITION_LIMIT;
    return limit > 0 && (limit === 1 || Object.values(s.positionCounts ?? {}).some(n => n >= limit - 1));
}

/**
 * Check for a repetition, an award to another seat or a verified immediate reply.
 *
 * @param before - Position before the candidate.
 * @param after - Position after playing it.
 * @param e - Lazy evaluation of the resulting position.
 * @param clock - Search budget polled while checking replies.
 * @returns True if one of these outcomes is found.
 */
export function concedes(before: FinityGameState, after: FinityGameState, e: () => Evaluation, clock: Budget) {
    if (after.endReason === 'repetition') return true;
    if (after.winners.length !== before.winners.length) {
        return after.winners[before.winners.length] !== before.config.playerColors[before.turnIndex];
    }
    if (settled(after)) return false;
    const next = e();
    return canFinish(next.seats[after.turnIndex]) && !!findWin(next, undefined, clock.check);
}
/** Lazily materialize search nodes. Cached children belong to this exact history. */
export class Node {
    private evaluation?: Evaluation;
    private readonly children = new Map<MoveAction, Node>();

    /**
     * Bind a node to its full move history and shared search budget.
     *
     * @param state - Position represented by this node.
     * @param clock - Search-wide limits and counters.
     * @param e - Optional precomputed evaluation.
     */
    constructor(readonly state: FinityGameState, readonly clock: Budget, e?: Evaluation) {
        this.evaluation = e;
    }

    /**
     * Evaluate this node on first access.
     *
     * @returns Cached assessment of this exact position.
     */
    get eval() {
        return this.evaluation ??= this.clock.evaluate(this.state);
    }

    /**
     * Apply an action once per move object for this parent.
     *
     * @param choice - Legal action with its selection priority.
     * @returns New or cached child sharing the search budget.
     */
    play(choice: Choice) {
        const old = this.children.get(choice.move);
        if (old) {
            this.clock.result.stats.cacheHits++;
            return old;
        }
        const child = new Node(applyMove(this.state, choice.move), this.clock);
        this.children.set(choice.move, child);
        return child;
    }
}
