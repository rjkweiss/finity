/**
 * @file Expose two-player Finity as learner decisions with seeded opponents, legal action IDs and
 * optional reward shaping.
 */

import type { ArrowColor, FinityGameState, GameConfig, MoveAction, PlayerColor } from '@finity/engine';
import { applyMove, createGame, generatePathPattern } from '@finity/engine';
import { RandomAgent, WeightedRandomAgent, MinimaxAgent, type PlayerAgent } from '@finity/agents';
import { encodeObservation, encodeMove, legalActions, makeLayout, type BoardLayout, type LegalActions } from './rl-encoding';

// =============================================================
// Seeding (identical to tools/selfplay/selfplay.ts; copied so this module
// does not have to import the client orchestrator that file depends on)
// =============================================================

/**
 * Draw a random sample.
 *
 * @returns One fraction in [0, 1).
 */
export type Rng = () => number;

/**
 * Initialize a repeatable pseudorandom stream.
 *
 * @param seed - Initial generator state.
 * @returns Stateful random fraction generator.
 */
export function mulberry32(seed: number): Rng {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * Derive independent episode and component seeds.
 *
 * @param parent - Parent random seed.
 * @param parts - Numeric keys in order, such as episode and component indices.
 * @returns Mixed unsigned seed.
 */
export function deriveSeed(parent: number, ...parts: number[]): number {
    let h = parent >>> 0;
    for (const p of parts) {
        h = Math.imul(h ^ (p + 0x9e3779b9), 0x85ebca6b) >>> 0;
        h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
        h = (h ^ (h >>> 16)) >>> 0;
    }
    return h;
}

// =============================================================
// Types
// =============================================================

export type OpponentKind = 'random' | 'weighted' | 'easy' | 'medium';
export const OPPONENT_KINDS: readonly OpponentKind[] = ['random', 'weighted', 'easy', 'medium'];

/**
 * Compute an extra reward across a learner decision.
 *
 * @param prev - Position before the learner moved.
 * @param next - Position after the move and any opponent replies.
 * @param me - Learner's color.
 * @returns Bonus added to the outcome reward.
 */
export type ShapingFn = (prev: FinityGameState, next: FinityGameState, me: PlayerColor) => number;

export interface EnvConfig {
    /** Cut a game after this many moves in total (default 300, as in tools/selfplay). */
    maxMoves?: number;
    /** Engine repetition limit; undefined keeps the engine default (3). */
    repetitionLimit?: number;
    /** Opponent pool sampled once per episode; default easy only. */
    opponents?: Array<{ kind: OpponentKind; weight?: number }>;
    shaping?: ShapingFn;
    /**
     * Reward for a drawn game (forced draw), from -1 to 1; default 0. -1 scores a draw like a loss, so a
     * learner that cannot win yet gains nothing by stalling (the trap three runs fell into).
     */
    drawReward?: number;
    /**
     * Construct the opponent for a new episode.
     *
     * @param kind - Opponent profile.
     * @param seed - Random seed for this episode's opponent.
     * @returns Fresh agent to play the other seat.
     */
    opponentFactory?: (kind: OpponentKind, seed: number) => PlayerAgent;
    /** Seed of the episode stream used when reset() is given no seed. */
    seed?: number;
}

export interface ResetOptions {
    seed?: number;
    seat?: PlayerColor;
    opponent?: OpponentKind;
    pattern?: ArrowColor[];
}

export type Outcome = 'win' | 'loss' | 'draw';

export interface StepInfo {
    seed: number;
    seat: PlayerColor;
    opponent: OpponentKind;
    /** Moves played so far by both sides. */
    plies: number;
    /** Wall-clock ms the opponent spent thinking during this call. */
    opponentMs: number;
    /** The shaping bonus included in this call's reward (0 without shaping), so a learner can log it apart. */
    shaping: number;
    outcome: Outcome | null;
    /** Engine end reason, 'move_cap', or 'no_legal_moves'; null while playing. */
    endReason: string | null;
}

export interface Transition {
    obs: Float32Array;
    /** Legal action indices; empty once the episode is over. */
    legal: number[];
    reward: number;
    terminated: boolean;
    truncated: boolean;
    info: StepInfo;
}

export class EpisodeFinishedError extends Error {
    constructor() {
        super('step() on a finished episode; call reset() first');
        this.name = 'EpisodeFinishedError';
    }
}

export class IllegalActionError extends Error {
    /**
     * Describe an action outside the current legal set.
     *
     * @param action - Requested action ID.
     * @param legalCount - Number of actions available.
     */
    constructor(public readonly action: number, public readonly legalCount: number) {
        super(`action ${action} is not legal here (${legalCount} legal actions)`);
        this.name = 'IllegalActionError';
    }
}

// =============================================================
// Opponents
// =============================================================

/**
 * Create a fresh opponent with seeded random play or fixed search work.
 *
 * @param kind - Requested training profile.
 * @param seed - Random stream seed for sampling agents.
 * @returns Random player, one-ply Easy or 240-node Medium for headless duels.
 */
function makeOpponent(kind: OpponentKind, seed: number): PlayerAgent {
    switch (kind) {
        case 'random': return new RandomAgent({ rng: mulberry32(seed) });
        case 'weighted': return new WeightedRandomAgent({ rng: mulberry32(seed) });
        case 'easy': return new MinimaxAgent({
            id: 'ai-easy', label: 'Easy (fixed depth)', maxDepth: 1,
            extensions: 0, openingReply: false, baseSetups: false,
        });
        case 'medium': return new MinimaxAgent({ id: 'ai-medium', label: 'Medium (240 nodes)', maxNodes: 240 });
    }
}

/**
 * Sample a training opponent by relative weight.
 *
 * @param pool - Nonempty pool with omitted weights treated as one.
 * @param rng - Random fraction generator.
 * @returns Kind of the selected opponent.
 */
function pickOpponent(pool: Array<{ kind: OpponentKind; weight?: number }>, rng: Rng): OpponentKind {
    const total = pool.reduce((s, p) => s + (p.weight ?? 1), 0);
    let r = rng() * total;
    for (const p of pool) {
        r -= p.weight ?? 1;
        if (r <= 0) return p.kind;
    }
    return pool[pool.length - 1].kind;
}

// =============================================================
// Environment
// =============================================================

const COLORS: PlayerColor[] = ['cyan', 'yellow'];

export class FinityEnv {
    readonly layout: BoardLayout = makeLayout(2);
    readonly maxMoves: number;

    private readonly config: EnvConfig;
    private readonly pool: Array<{ kind: OpponentKind; weight?: number }>;

    private state!: FinityGameState;
    private me!: PlayerColor;
    private opp!: PlayerColor;
    private oppKind!: OpponentKind;
    private agent: PlayerAgent | null = null;
    private abort = new AbortController();
    private legal: LegalActions = { indices: [], byIndex: new Map() };
    private seed = 0;
    private episode = 0;
    private done = true;
    private anomaly: string | null = null;

    /**
     * Configure a two-player learner and validate the outcome reward and opponent kinds.
     *
     * @param config - Optional seed, opponents, reward settings and limits. The default cap is 300
     *   plies.
     * @throws For out-of-range draw rewards or unrecognized opponent kinds.
     */
    constructor(config: EnvConfig = {}) {
        if (config.drawReward !== undefined && !(Number.isFinite(config.drawReward) && config.drawReward >= -1 && config.drawReward <= 1)) {
            throw new Error(`drawReward must be a number from -1 to 1, got ${config.drawReward}`);
        }
        this.config = config;
        this.maxMoves = config.maxMoves ?? 300;
        this.pool = config.opponents?.length ? config.opponents : [{ kind: 'easy' }];
        for (const p of this.pool) {
            if (!OPPONENT_KINDS.includes(p.kind)) throw new Error(`unknown opponent kind "${p.kind}"`);
        }
    }

    /**
     * Read the flat observation width.
     *
     * @returns Number of features per observation.
     */
    get obsDim(): number { return this.layout.obsDim; }

    /**
     * Read the size of the full action space.
     *
     * @returns Number of possible action IDs before masking.
     */
    get actionCount(): number { return this.layout.actionCount; }

    /**
     * Identify the current learner.
     *
     * @returns Seat color assigned by reset.
     */
    get seat(): PlayerColor { return this.me; }

    /**
     * Inspect the current engine board.
     *
     * @returns Read-only view of the episode state, shared with the environment.
     */
    get currentState(): Readonly<FinityGameState> { return this.state; }

    /**
     * Encode an engine move at the learner's current decision.
     *
     * @param move - Move expressed in engine coordinates.
     * @returns Flat action ID for this position.
     */
    actionIndexOf(move: MoveAction): number {
        return encodeMove(this.layout, this.state, this.me, move);
    }

    /**
     * Start a seeded duel, dispose the prior opponent and play any opening reply.
     *
     * @param opts - Optional overrides for seed, pattern, learner seat and opponent.
     * @returns Promise of the first observation, legal IDs and episode metadata
     */
    async reset(opts: ResetOptions = {}): Promise<Omit<Transition, 'reward' | 'terminated' | 'truncated'>> {
        this.agent?.dispose?.();
        this.abort.abort({ kind: 'new-game' });
        this.abort = new AbortController();

        this.seed = opts.seed ?? deriveSeed(this.config.seed ?? 0, this.episode);
        this.episode++;

        const pattern = opts.pattern ?? generatePathPattern(mulberry32(deriveSeed(this.seed, 0)));
        this.me = opts.seat ?? (mulberry32(deriveSeed(this.seed, 1))() < 0.5 ? 'cyan' : 'yellow');
        this.opp = this.me === 'cyan' ? 'yellow' : 'cyan';
        this.oppKind = opts.opponent ?? pickOpponent(this.pool, mulberry32(deriveSeed(this.seed, 2)));
        this.agent = (this.config.opponentFactory ?? makeOpponent)(this.oppKind, deriveSeed(this.seed, 3));

        const gameConfig: GameConfig = {
            playerColors: [...COLORS],
            boardSize: 2,
            ...(this.config.repetitionLimit !== undefined ? { repetitionLimit: this.config.repetitionLimit } : {}),
        };
        this.state = createGame(gameConfig, pattern);
        this.done = false;
        this.anomaly = null;

        // Seat 'yellow' moves second: the opponent opens before the learner's first decision.
        const opponentMs = await this.playOpponent();
        this.prepareDecision();
        return {
            obs: this.observe(),
            legal: this.done ? [] : this.legal.indices,
            info: this.info(opponentMs),
        };
    }

    /**
     * Play one learner action followed by the opponent's turn when due.
     *
     * @param action - Action ID from the most recent legal list.
     * @returns Promise of the next observation, legal IDs, reward, end flags and metadata.
     * @throws Rejects finished episodes, illegal action IDs and opponent failures.
     */
    async step(action: number): Promise<Transition> {
        if (this.done) throw new EpisodeFinishedError();
        const move = this.legal.byIndex.get(action);
        if (!move) throw new IllegalActionError(action, this.legal.indices.length);

        const prev = this.state;
        this.state = applyMove(prev, move);
        const opponentMs = await this.playOpponent();
        this.prepareDecision();

        const terminated = this.state.playStatus === 'over' || this.anomaly !== null;
        const truncated = !terminated && this.cut();
        this.done = terminated || truncated;

        const outcome = this.outcome();
        const bonus = this.config.shaping ? this.config.shaping(prev, this.state, this.me) : 0;
        const terminal = outcome === 'win' ? 1 : outcome === 'loss' ? -1 : outcome === 'draw' ? (this.config.drawReward ?? 0) : 0;
        const reward = terminal + bonus;

        return {
            obs: this.observe(),
            legal: this.done ? [] : this.legal.indices,
            reward,
            terminated,
            truncated,
            info: this.info(opponentMs, bonus),
        };
    }

    /**
     * Dispose the opponent, abort outstanding work and mark the episode done.
     *
     * @returns No value.
     */
    close(): void {
        this.agent?.dispose?.();
        this.abort.abort({ kind: 'disposed' });
        this.agent = null;
        this.done = true;
    }

    // -------------------------- internals --------------------------------

    /**
     * Resolve the current turn index.
     *
     * @returns Player due to move during active play.
     */
    private current(): PlayerColor {
        return this.state.config.playerColors[this.state.turnIndex];
    }

    /**
     * Check whether a still-active game reached its move cap.
     *
     * @returns True when the episode should truncate.
     */
    private cut(): boolean {
        return this.state.playStatus === 'playing' && this.state.moveHistory.length >= this.maxMoves;
    }

    /**
     * Run opponent turns until the learner acts, play ends or a limit intervenes.
     *
     * @returns Promise of elapsed opponent decision time in milliseconds.
     * @throws Rejects when the opponent returns an action outside its legal mask.
     */
    private async playOpponent(): Promise<number> {
        let ms = 0;
        while (this.state.playStatus === 'playing' && !this.cut() && this.current() === this.opp) {
            const color = this.opp;
            const legal = legalActions(this.layout, this.state, color);
            if (legal.indices.length === 0) {
                this.anomaly = 'no_legal_moves';
                break;
            }
            const t0 = performance.now();
            // Agents get a clone, as in GameOrchestrator: they cannot mutate the canonical state.
            const move = await this.agent!.move(color, structuredClone(this.state), {
                signal: this.abort.signal,
                moveIndex: this.state.moveHistory.length,
            });
            ms += performance.now() - t0;

            const idx = encodeMove(this.layout, this.state, color, move);
            if (!legal.byIndex.has(idx)) {
                throw new Error(`opponent ${this.oppKind} played an illegal move at ply ${this.state.moveHistory.length}: ${JSON.stringify(move)}`);
            }
            this.state = applyMove(this.state, move);
        }
        return ms;
    }

    /**
     * Refresh legal IDs and detect positions with no available action.
     *
     * @returns No value.
     * @throws If the learner is not the next player at a live decision.
     */
    private prepareDecision(): void {
        this.legal = { indices: [], byIndex: new Map() };
        if (this.anomaly || this.state.playStatus !== 'playing' || this.cut()) return;
        if (this.current() !== this.me) throw new Error(`expected ${this.me} to move, engine says ${this.current()}`);
        this.legal = legalActions(this.layout, this.state, this.me);
        if (this.legal.indices.length === 0) this.anomaly = 'no_legal_moves';
        this.done = this.anomaly !== null;
    }

    /**
     * Translate the final board to a learner result, treating an anomaly as a draw and a winnerless
     * repetition as a loss.
     *
     * @returns Win, loss or draw, or null while play remains open.
     */
    private outcome(): Outcome | null {
        if (this.anomaly) return 'draw';
        const s = this.state;
        if (s.playStatus !== 'over') return null;
        if (s.winners.length > 0) return s.winners[0] === this.me ? 'win' : 'loss';
        // The training reward assigns a loss to a winnerless repetition.
        // See paired evaluation for scoring.
        return s.endReason === 'repetition' ? 'loss' : 'draw';
    }

    /**
     * Encode the current state from the learner's seat.
     *
     * @returns Float32 feature vector scaled for this episode's move cap.
     */
    private observe(): Float32Array {
        return encodeObservation(this.state, this.me, this.layout, { maxMoves: this.maxMoves });
    }

    /**
     * Summarize the current episode and most recent transition.
     *
     * @param opponentMs - Opponent decision time in milliseconds.
     * @param shaping - Additional reward from the shaping hook, default zero.
     * @returns Step metadata including seat, seed, opponent, timing and outcome.
     */
    private info(opponentMs: number, shaping=0): StepInfo {
        const s = this.state;
        return {
            seed: this.seed,
            seat: this.me,
            opponent: this.oppKind,
            plies: s.moveHistory.length,
            opponentMs,
            shaping,
            outcome: this.outcome(),
            endReason: this.anomaly ?? (s.playStatus === 'over' ? (s.endReason ?? null) : this.cut() ? 'move_cap' : null),
        };
    }
}
