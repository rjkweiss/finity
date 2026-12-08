/**
 * Finity RL — Headless environment
 *
 * Wraps the pure engine in the interface a learner expects (reset / step /
 * observation / legal-action mask / reward) with no UI and no browser. The
 * opponent lives INSIDE the environment, so from the learner's side this is a
 * single-agent problem: step(action) applies the learner's move, lets the
 * opponent reply, and returns the next position the learner has to decide on.
 *
 * Choices, each backed by a measurement in docs/rl/design.md:
 *
 *  - The engine is driven directly (createGame / applyMove / legalMoves), not
 *    through GameOrchestrator. The orchestrator adds timers, events and a
 *    recorder an RL loop does not want, but its RULES are mirrored exactly:
 *    agents get a structuredClone of the state, an opponent's illegal move is
 *    an error, and a game is cut at maxMoves after the move that reaches it.
 *  - Every random draw derives from one seed (pattern, seat, opponent choice,
 *    opponent RNG), so reset({ seed }) replays the same game.
 *  - An illegal action index THROWS. Masking makes it impossible unless the
 *    learner or the mask plumbing is broken, and a silent penalty would hide
 *    that bug inside the reward signal.
 *  - Hitting maxMoves is `truncated`, not `terminated`: the cap is a harness
 *    limit, not a rule, and a learner must bootstrap through it. Everything
 *    the engine itself ends (win, forced draw, repetition) is `terminated`.
 *  - The base reward is terminal only (+1 win, -1 loss, 0 draw). Heuristic
 *    shaping is a separate, optional hook, because heuristics are the variable
 *    under study and must be switched on and off cleanly.
 */

import type { ArrowColor, FinityGameState, GameConfig, MoveAction, PlayerColor } from '@finity/engine';
import { applyMove, createGame, generatePathPattern } from '@finity/engine';
import { RandomAgent, WeightedRandomAgent, createBuiltinAgent, type PlayerAgent } from '@finity/agents';
import { encodeObservation, encodeMove, legalActions, makeLayout, type BoardLayout, type LegalActions } from './rl-encoding';

// =============================================================
// Seeding (identical to tools/selfplay/selfplay.ts; copied so this module
// does not have to import the client orchestrator that file depends on)
// =============================================================

export type Rng = () => number;

export function mulberry32(seed: number): Rng {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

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
 * Extra reward added to the terminal reward at every learner decision point.
 * `prev` is the position the learner just moved from, `next` the position it
 * now faces (or the final position). Potential-based shaping, gamma * phi(next)
 * - phi(prev) with phi = 0 at game end, is the form that provably keeps the
 * optimal policy; the env does not enforce that, the caller chooses.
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
     * Replace how opponents are built (default: the built-in agents). Tests use
     * it to inject a misbehaving agent; self-play against past snapshots of the
     * learner will use it too.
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
    constructor(public readonly action: number, public readonly legalCount: number) {
        super(`action ${action} is not legal here (${legalCount} legal actions)`);
        this.name = 'IllegalActionError';
    }
}

// =============================================================
// Opponents
// =============================================================

/**
 * A FRESH instance per episode. MinimaxAgent keeps per-game memory (rings the
 * opponent knocked off, expected rings); it resets itself when it sees a new
 * colour|pattern or a shorter move history, but a new instance makes that
 * isolation certain instead of inferred.
 */
function makeOpponent(kind: OpponentKind, seed: number): PlayerAgent {
    switch (kind) {
        case 'random': return new RandomAgent({ rng: mulberry32(seed) });
        case 'weighted': return new WeightedRandomAgent({ rng: mulberry32(seed) });
        case 'easy':
        case 'medium': return createBuiltinAgent(kind, 2, seed);
    }
}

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

    get obsDim(): number { return this.layout.obsDim; }
    get actionCount(): number { return this.layout.actionCount; }
    /** The learner's colour this episode. */
    get seat(): PlayerColor { return this.me; }
    /** Read-only view of the current position (tests, adapters; do not mutate). */
    get currentState(): Readonly<FinityGameState> { return this.state; }

    /** Action index of an engine move at the current decision point (for adapting agents that return moves). */
    actionIndexOf(move: MoveAction): number {
        return encodeMove(this.layout, this.state, this.me, move);
    }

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

    close(): void {
        this.agent?.dispose?.();
        this.abort.abort({ kind: 'disposed' });
        this.agent = null;
        this.done = true;
    }

    // ---- internals ------------------------------------------------------

    private current(): PlayerColor {
        return this.state.config.playerColors[this.state.turnIndex];
    }

    /** True once the position has reached the move cap while still in play. */
    private cut(): boolean {
        return this.state.playStatus === 'playing' && this.state.moveHistory.length >= this.maxMoves;
    }

    /** Let the opponent move until it is the learner's turn, or the game stops. */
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

    /** Compute the learner's legal actions if there is a decision to make. */
    private prepareDecision(): void {
        this.legal = { indices: [], byIndex: new Map() };
        if (this.anomaly || this.state.playStatus !== 'playing' || this.cut()) return;
        if (this.current() !== this.me) throw new Error(`expected ${this.me} to move, engine says ${this.current()}`);
        this.legal = legalActions(this.layout, this.state, this.me);
        if (this.legal.indices.length === 0) this.anomaly = 'no_legal_moves';
        this.done = this.anomaly !== null;
    }

    private outcome(): Outcome | null {
        if (this.anomaly) return 'draw';
        const s = this.state;
        if (s.playStatus !== 'over') return null;
        if (s.winners.length > 0) return s.winners[0] === this.me ? 'win' : 'loss';
        // Repetition voids the game for BOTH players; ai-common scores it as a loss for the mover.
        return s.endReason === 'repetition' ? 'loss' : 'draw';
    }

    private observe(): Float32Array {
        return encodeObservation(this.state, this.me, this.layout, { maxMoves: this.maxMoves });
    }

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
