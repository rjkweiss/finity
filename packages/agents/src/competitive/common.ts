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
    exploration?: number;
    rolloutPlies?: number;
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
    /** The original MCTS leader and the threats behind a defensive override. */
    cover?: {
        original: MoveAction; threats: PlayerColor[]; rank: number;
        /** Every reply to the original concedes. The replacement permits this reply. */
        verified?: { replies: number; awards: number; witness: MoveAction };
    };
    stats: {
        elapsedMs: number;
        depth: number;
        nodes: number;
        iterations: number;
        cutoffs: number;
        /** Principal variation search counts when enabled in minimax. */
        pvs?: { probes: number; fullSearches: number };
        cacheHits: number;
        transpositions: number;
        legalMoves: number;
        stop: 'win' | 'proven' | 'opening' | 'time' | 'nodes' | 'depth' | 'iterations' | 'forced';
    };
    /** Root candidates. Scores on cutoff lines can be bounds in minimax. */
    alternatives: { move: MoveAction; score: number; visits?: number; bound?: 'exact' | 'upper' }[];
}

export const STOP = Symbol('budget exhausted');
export function checkRange(name: string, value: number, min: number, max: number, integer = true) {
    if (!Number.isFinite(value) || (integer && !Number.isInteger(value)) || value < min || value > max) {
        throw new RangeError(`Invalid ${name}: ${value}`);
    }
    return value;
}

export function randomSource(seed: number) {
    let t = seed >>> 0;
    return () => {
        t = (t + 0x6d2b79f5) | 0;
        let z = Math.imul(t ^ (t >>> 15), 1 | t);
        z ^= z + Math.imul(z ^ (z >>> 7), 61 | z);
        return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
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

    constructor(readonly root: FinityGameState, algorithm: A, o: SearchOptions) {
        this.basePressure = o.basePressure ?? DEFAULT_BASE_PRESSURE;
        this.signal = o.signal;
        this.signal?.throwIfAborted();
        const fixed = algorithm === 'minimax' ? o.maxDepth != null || o.maxNodes != null : o.iterations != null;
        const ms = o.timeMs ?? (fixed ? Infinity : 1200);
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
    check = () => {
        this.signal?.throwIfAborted();
        if (performance.now() >= this.deadline) {
            this.result.stats.stop = 'time';
            throw STOP;
        }
    };

    /**
     * Transpositions may reuse only board features. Never cache legal moves,
     * draw counters, repetition results or tree bounds under a board-only key.
     * Pattern, weights and defaulted seats are constant during one search.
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

    count() {
        this.check();
        if (this.result.stats.nodes >= this.maxNodes) {
            this.result.stats.stop = 'nodes';
            throw STOP;
        }
        this.result.stats.nodes++;
    }

    finish() {
        this.result.stats.elapsedMs = performance.now() - this.start;
        return this.result;
    }

    select(move: MoveAction, score = 0) {
        this.result.move = move;
        this.result.score = score;
        this.result.line = [move];
    }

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
        const choices = order(e, this.moves);
        this.select(choices[0].move);
        if (choices.length === 1) return;
        return { e, choices };
    }
}

/** Keep play from ever reaching an invalid turn after forfeits. */
export function settled(s: FinityGameState) {
    return isGameOver(s) || s.winners.length + s.defaulted.length >= s.config.playerColors.length - 1;
}

/** The configured threshold can differ from the usual three occurrences. */
export function repetitionRisk(s: FinityGameState) {
    const limit = s.config.repetitionLimit ?? DEFAULT_REPETITION_LIMIT;
    return limit > 0 && (limit === 1 || Object.values(s.positionCounts ?? {}).some(n => n >= limit - 1));
}

/**
 * Test whether this move literally awards the next finish, or lets the next
 * player take it on their turn. Other seats are not assumed to cooperate.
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
    constructor(readonly state: FinityGameState, readonly clock: Budget, e?: Evaluation) {
        this.evaluation = e;
    }

    get eval() {
        return this.evaluation ??= this.clock.evaluate(this.state);
    }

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
