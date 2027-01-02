/**
 * @file Coordinate one game across asynchronous agents, enforcing turn limits, recording moves and
 * notifying subscribers.
 */

import {
    applyMove,
    createGame,
    currentPlayer,
    isGameOver,
    legalMoves as engineLegalMoves,
    type ArrowColor,
    type FinityGameState,
    type GameConfig,
    type GameResult,
    type MoveAction,
    type PlayerColor,
    type RecordedMove,
} from '@finity/engine';
import {
    IllegalMoveError,
    MoveAbortedError,
    MoveTimeoutError,
    type AbortReason,
    type AgentType,
    type PlayerAgent,
} from '@finity/agents';

/** Recorder operations the controller uses at game and turn boundaries. */
export interface GameRecorderLike {

    /**
     * Start or reset a recording.
     *
     * @param initialState - Position before the first new action.
     * @returns No value.
     */
    begin?(initialState: FinityGameState): void;

    /**
     * Append a successfully applied action.
     *
     * @param move - Applied engine move.
     * @param color - Seat that took the turn.
     * @param state - Position after applying the move.
     * @returns No value.
     */
    recordMove(move: MoveAction, color: PlayerColor, state: FinityGameState): void;

    /**
     * Close the recording with the completed outcome.
     *
     * @param result - Final result and position.
     * @returns No value.
     */
    finalize(result: GameResult): void;
}

export type PlayMode = 'paused' | 'playing';

/** PlayerColor is a strict 4-member union, so the agent map is partial — a 2-player
 *  game only fills cyan/yellow. */
export type AgentMap = Partial<Record<PlayerColor, PlayerAgent>>;

export interface OrchestratorEvents {
    /**
     * Respond to a published game state.
     *
     * @param state - Current controller state, treated as read-only.
     * @returns No value.
     */
    state: (state: FinityGameState) => void;

    /**
     * Observe a new agent request.
     *
     * @param info - Acting color and zero-based move index.
     * @returns No value.
     */
    'turn:start': (info: { color: PlayerColor; moveIndex: number }) => void;

    /**
     * Observe a successfully applied turn.
     *
     * @param info - Acting color, index and accepted move.
     * @returns No value.
     */
    'turn:end': (info: { color: PlayerColor; moveIndex: number; move: MoveAction }) => void;

    /**
     * Receive the finalized outcome.
     *
     * @param result - Result after end callbacks and recording.
     * @returns No value.
     */
    'game:over': (result: GameResult) => void;

    /**
     * Handle an exception reported by the turn loop.
     *
     * @param error - Error that paused play.
     * @returns No value.
     */
    error: (error: Error) => void;

    /**
     * Keep playback controls synchronized with the loop.
     *
     * @param mode - New paused or playing mode.
     * @returns No value.
     */
    mode: (mode: PlayMode) => void;
}

export interface OrchestratorOptions {
    config: GameConfig;
    agents: AgentMap;
    /** Eight indicators in traversal order. Required unless initialState is supplied. */
    pathPattern?: ArrowColor[];
    recorder?: GameRecorderLike;
    /** Per-agent-type move budget in ms. `null` = no limit (the default for humans). */
    timeouts?: Partial<Record<AgentType, number | null>>;
    /** Optional restored position. Takes precedence over pathPattern. */
    initialState?: FinityGameState;
    /** Check every submitted move against legalMoves before applying it. Defaults to true. */
    validateMoves?: boolean;
    /** Pause between automatic turns in milliseconds. Defaults to zero and never delays step(). */
    turnDelayMs?: number;
    /** Controller fallback on position hashes. Omitted or null means five. The engine has its own rule. */
    repetitionLimit?: number | null;
    /** Stop at this many moves. Defaults to 1,000. Pass null to disable the cap. */
    maxMoves?: number | null;
    /**
     * Supply the controller's time source.
     *
     * @returns Current time in milliseconds.
     */
    now?: () => number; // injectable clock for deterministic tests
}

const DEFAULT_TIMEOUTS: Record<AgentType, number | null> = {
    'human-local': null,
    'human-remote': null,
    scripted: null,
    'ai-builtin': 30_000,
    'ai-custom': 10_000,
    'ai-ml': 15_000,
};

export class GameOrchestrator {
    private state: FinityGameState;
    private readonly agents: AgentMap;
    private readonly recorder?: GameRecorderLike;
    private readonly timeouts: Record<AgentType, number | null>;

    /**
     * Read time for opponent notifications and duration tracking.
     *
     * @returns Timestamp in milliseconds.
     */
    private readonly now: () => number;
    private readonly initialState: FinityGameState;
    private readonly validateMoves: boolean;
    private readonly repetitionLimit: number | null;
    private readonly maxMoves: number | null;
    private readonly positionCounts = new Map<string, number>();

    private turnDelayMs: number;
    private playMode: PlayMode = 'paused';
    private turnInFlight = false;
    private inFlight: Promise<void> | null = null;
    private running = false;
    private currentAbort: AbortController | null = null;
    private startedAt: number;
    private result: GameResult | null = null;
    private stopReason: GameResult['reason'] | null = null;
    private forfeitedBy: PlayerColor | null = null;

    private listeners: { [K in keyof OrchestratorEvents]: Set<OrchestratorEvents[K]> } = {
        state: new Set(),
        'turn:start': new Set(),
        'turn:end': new Set(),
        'game:over': new Set(),
        mode: new Set(),
        error: new Set(),
    };

    /**
     * Initialize a paused game, start recording and notify agents.
     *
     * @param opts - Configuration, assigned agents, initial state or pattern, and optional limits,
     *   clock and recorder.
     * @throws If both a starting position and a path pattern are absent.
     */
    constructor(opts: OrchestratorOptions) {
        this.now = opts.now ?? (() => Date.now());
        if (opts.initialState) {
            this.initialState = opts.initialState;
        } else if (opts.pathPattern) {
            this.initialState = createGame(opts.config, opts.pathPattern);
        } else {
            throw new Error('GameOrchestrator needs either `initialState` or `pathPattern` (the engine does not generate the cone pattern).');
        }
        this.state = this.initialState;
        this.agents = opts.agents;
        this.recorder = opts.recorder;
        this.recorder?.begin?.(this.initialState);
        this.timeouts = { ...DEFAULT_TIMEOUTS, ...(opts.timeouts ?? {}) };
        this.validateMoves = opts.validateMoves ?? true;
        this.turnDelayMs = Math.max(0, opts.turnDelayMs ?? 0);
        this.repetitionLimit = opts.repetitionLimit ?? 5;
        this.maxMoves = opts.maxMoves === undefined ? 1000 : opts.maxMoves;
        this.startedAt = this.now();
        for (const agent of this.allAgents()) agent.onGameStart?.(opts.config);
    }

    /**
     * Read the controller's original starting position.
     *
     * @returns Initial or restored state supplied at construction.
     */
    getInitialState(): FinityGameState {
        return this.initialState;
    }

    /**
     * Read the live game without cloning it.
     *
     * @returns Current state reference for read-only use.
     */
    getState(): FinityGameState {
        return this.state;
    }

    /**
     * Inspect the recorded outcome.
     *
     * @returns Final result, or null until completion.
     */
    getResult(): GameResult | null {
        return this.result;
    }

    /**
     * Read the automatic loop's requested mode.
     *
     * @returns Playing or paused.
     */
    getPlayMode(): PlayMode {
        return this.playMode;
    }

    /**
     * Resolve the active turn index.
     *
     * @returns Acting seat during play. Check isOver before requesting a move.
     */
    currentColor(): PlayerColor {
        return currentPlayer(this.state);
    }

    /**
     * Generate the filtered actions for this turn.
     *
     * @returns Current seat's legal actions.
     */
    legalMoves(): MoveAction[] {
        return engineLegalMoves(this.state, this.currentColor());
    }

    /**
     * Look up the controller assigned to a seat.
     *
     * @param color - Seat color to look up.
     * @returns Registered agent, or undefined for an unassigned color.
     */
    agentFor(color: PlayerColor): PlayerAgent | undefined {
        return this.agents[color];
    }

    /**
     * Check whether the board has reached its terminal state.
     *
     * @returns True when play has ended.
     */
    isOver(): boolean {
        return this.state.playStatus === 'over' || isGameOver(this.state);
    }
    /**
     * Set the delay used between subsequent automated turns.
     *
     * @param ms - Milliseconds to wait, clamped to at least zero.
     * @returns No value.
     */
    setTurnDelay(ms: number): void {
        this.turnDelayMs = Math.max(0, ms);
    }

    /**
     * Inspect the configured autoplay pacing.
     *
     * @returns Delay in milliseconds.
     */
    getTurnDelay(): number {
        return this.turnDelayMs;
    }

    /**
     * Observe published board states.
     *
     * @param onState - Callback receiving the current state.
     * @returns Function that unregisters the listener.
     */
    subscribe(onState: OrchestratorEvents['state']): () => void {
        return this.on('state', onState);
    }

    /**
     * Register a typed game event handler.
     *
     * @param event - Event name.
     * @param handler - Listener for this event's payload.
     * @returns Function that removes this handler.
     */
    on<K extends keyof OrchestratorEvents>(event: K, handler: OrchestratorEvents[K]): () => void {
        this.listeners[event].add(handler);
        return () => this.listeners[event].delete(handler);
    }

    /**
     * Notify the listeners for one event synchronously.
     *
     * @param event - Event name.
     * @param args - Arguments matching the event's handler signature.
     * @returns No value.
     */
    private emit<K extends keyof OrchestratorEvents>(
        event: K,
        ...args: Parameters<OrchestratorEvents[K]>
    ): void {
        for (const handler of this.listeners[event]) {
            (handler as (...a: unknown[]) => void)(...(args as unknown[]));
        }
    }

    /**
     * Start or resume autoplay, sharing any turn already underway.
     *
     * @returns Promise of the final result or null when paused or already running. Turn errors reject
     *   the promise.
     */
    async play(): Promise<GameResult | null> {
        // set the mode first so play() acts as "resume" when a loop is already running
        this.setPlayMode('playing');
        if (this.running) return this.result
        this.running = true;

        try {
            while (this.playMode === 'playing' && !this.isOver()) {
                if (this.inFlight) {
                    await this.inFlight.catch(() => undefined);
                } else {
                    await this.runTurn();
                }
                await this.interTurnDelay();
            }
        } finally {
            this.running = false;
        }

        return this.result;
    }

    /**
     * Stop further automatic turns while allowing an outstanding request to settle.
     *
     * @returns No value.
     */
    pause(): void {
        this.setPlayMode('paused');
    }

    /**
     * Play one undelayed turn when idle, or pause a running loop.
     *
     * @returns Promise settling after the turn or immediately if no turn starts.
     */
    async step(): Promise<void> {
        if (this.running) {
            this.pause();
            return;
        }
        if (this.inFlight || this.isOver()) return;
        await this.runTurn();
    }

    /**
     * Track a turn until it settles and clear only its own pending reference.
     *
     * @returns Promise of turn completion or failure.
     */
    private runTurn(): Promise<void> {
        const turn: Promise<void> = this.playTurn().finally(() => {
            if (this.inFlight === turn) this.inFlight = null;
        });
        this.inFlight = turn;

        return turn;
    }

    /**
     * Update playback mode and emit an event only on change.
     *
     * @param mode - Requested loop mode.
     * @returns No value.
     */
    private setPlayMode(mode: PlayMode): void {
        if (this.playMode === mode) return;
        this.playMode = mode;
        this.emit('mode', mode);
    }

    /**
     * Record a concession and cancel any request for that seat.
     *
     * @param color - Player leaving the game.
     * @returns No value.
     */
    concede(color: PlayerColor): void {
        if (this.isOver() || this.state.defaulted.includes(color)) return;

        // cancel the conceder's pending move, if they are the one on the clock
        if (this.currentColor() === color) this.abortCurrentTurn({ kind: 'resign', color });
        this.markDefault(color, 'concession');
    }

    /**
     * Send a cancellation signal without directly changing standings.
     *
     * @param reason - Reason forwarded to the current agent.
     * @returns No value.
     */
    abortCurrentTurn(reason: AbortReason): void {
        this.currentAbort?.abort(reason);
    }

    /**
     * Cancel the current request, pause play, clear results and restart recording.
     *
     * @param toState - Optional position to display in place of the original starting state.
     * @returns No value.
     */
    reset(toState?: FinityGameState): void {
        this.abortCurrentTurn({ kind: 'new-game' });
        this.setPlayMode('paused');
        this.result = null;
        this.stopReason = null;
        this.forfeitedBy = null;

        this.startedAt = this.now();
        this.state = toState ?? this.initialState;
        this.recorder?.begin?.(this.state);
        this.notifyState();
        this.positionCounts.clear();
    }

    /**
     * Pause the game, cancel the active request and release agents and listeners.
     *
     * @returns No value.
     */
    dispose(): void {
        // stop the play() loop once the aborted turn unwinds
        this.setPlayMode('paused');
        this.abortCurrentTurn({ kind: 'disposed' });
        for (const agent of this.allAgents()) agent.dispose?.();
        (Object.keys(this.listeners) as (keyof OrchestratorEvents)[]).forEach((k) =>
            this.listeners[k].clear(),
        );
    }

    /**
     * Retire a seat and either pass the turn or rank the last remaining player.
     *
     * @param color - Seat to remove from rotation.
     * @param reason - Reason to retain for the outcome.
     * @returns No value.
     */
    private markDefault(color: PlayerColor, reason: GameResult['reason']): void {
        if (this.state.defaulted.includes(color)) return;

        this.stopReason = reason;
        this.forfeitedBy = color;
        this.state = {
            ...this.state,
            defaulted: [...this.state.defaulted, color]
        };

        const remaining = this.state.config.playerColors.filter(
            (c) => !this.state.winners.includes(c) && !this.state.defaulted.includes(c)
        );

        if (remaining.length <= 1) {
            // the last player standing finishes ahead of every defaulter
            const winners = remaining.length === 1
                ? [...this.state.winners, remaining[0]]
                : this.state.winners;
            this.state = {
                ...this.state,
                winners,
                playStatus: 'over',
                ranking: [
                    ...winners.map((w) => [w]),
                    ...(this.state.defaulted.length > 0 ? [[...this.state.defaulted]] : [])
                ],
            };
            this.finishGame();
            return;
        }

        // Hand the turn on - engine skips defaulted players in advanceTurn
        if (this.state.config.playerColors[this.state.turnIndex] === color) {
            this.state = { ...this.state, turnIndex: this.nextActiveTurnIndex() };
        }
        this.notifyState();
    }

    /**
     * Scan cyclically past finished and defaulted players.
     *
     * @returns Next continuing index, falling back to the current index if none exists.
     */
    private nextActiveTurnIndex(): number {
        const colors = this.state.config.playerColors;
        let idx = this.state.turnIndex;
        for (let i = 0; i < colors.length; i++) {
            idx = (idx + 1) % colors.length;
            const c = colors[idx];

            if (!this.state.winners.includes(c) && !this.state.defaulted.includes(c)) return idx;
        }

        return this.state.turnIndex;
    }

    /**
     * Request a move on a cloned state, validate when enabled, apply it and publish the result.
     *
     * @returns Promise resolving after a completed or externally cancelled request.
     * @throws Rejects overlapping turns, missing agents, timeouts, illegal moves and other agent
     *   errors.
     */
    private async playTurn(): Promise<void> {
        if (this.turnInFlight) throw new Error('A turn is already in flight');
        if (this.isOver()) return;

        this.turnInFlight = true;
        const color = this.currentColor();
        const agent = this.agents[color];
        if (!agent) {
            this.turnInFlight = false;
            throw new Error(`No agent registered for color "${color}"`);
        }
        const moveIndex = this.state.moveHistory.length;
        const ac = new AbortController();
        this.currentAbort = ac;
        this.emit('turn:start', { color, moveIndex });

        const budget = this.timeouts[agent.type];
        let timer: ReturnType<typeof setTimeout> | undefined;
        if (budget != null) {
            timer = setTimeout(() => ac.abort({ kind: 'timeout' } as AbortReason), budget);
        }

        try {
            // Agents receive a clone — they cannot mutate the canonical state.
            const snapshot = structuredClone(this.state);

            let move: MoveAction;
            try {
                move = await this.callWithAbort(agent, color, snapshot, ac, moveIndex, budget);
            } catch (err) {
                if (err instanceof MoveTimeoutError) {
                    this.markDefault(color, 'timeout');
                    throw err;
                }
                if (err instanceof MoveAbortedError) return; // cancelled externally — don't advance
                throw err;
            }

            // Validate against the canonical state after the agent used a private clone.
            if (this.validateMoves && !this.isLegal(color, move)) {
                this.markDefault(color, 'forfeit');
                throw new IllegalMoveError(color, move, 'not in legalMoves()');
            }

            this.state = applyMove(this.state, move);

            // This fallback uses the side-aware hash after each applied move.
            if (this.repetitionLimit != null && this.state.playStatus === 'playing') {
                const n = (this.positionCounts.get(this.state.zobristHash) ?? 0) + 1;
                this.positionCounts.set(this.state.zobristHash, n);
                if (n >= this.repetitionLimit) {
                    this.state = { ...this.state, playStatus: 'over' };
                    this.stopReason = 'repetition';
                }
            }

            // Absolute cap so no agent pairing can produce an unbounded game
            if (this.maxMoves != null && this.state.playStatus === 'playing'
                && this.state.moveHistory.length >= this.maxMoves) {
                this.state = { ...this.state, playStatus: 'over' };
                this.stopReason = 'move_cap';
            }

            this.recorder?.recordMove(move, color, this.state);
            this.broadcastOpponentMove(color, move, moveIndex);
            this.emit('turn:end', { color, moveIndex, move });
            this.notifyState();

            if (this.isOver()) this.finishGame();
        } catch (err) {
            const e = err instanceof Error ? err : new Error(String(err));
            this.setPlayMode('paused');
            this.emit('error', e);
            throw e;
        } finally {
            if (timer) clearTimeout(timer);
            this.currentAbort = null;
            this.turnInFlight = false;
        }
    }

    /**
     * Apply pacing only before a continuing nonlocal-human turn during autoplay.
     *
     * @returns Promise that resolves after any applicable wait.
     */
    private async interTurnDelay(): Promise<void> {
        if (this.turnDelayMs <= 0) return;
        if (this.playMode !== 'playing' || this.isOver()) return;
        if (this.agents[this.currentColor()]?.type === 'human-local') return;
        await new Promise((resolve) => setTimeout(resolve, this.turnDelayMs));
    }

    /**
     * Check the current signal's cancellation reason.
     *
     * @param ac - Abort controller for the request.
     * @returns True for a timeout abort.
     */
    private abortedByTimeout(ac: AbortController): boolean {
        return ac.signal.aborted && (ac.signal.reason as AbortReason | undefined)?.kind === 'timeout';
    }

    /**
     * Stop waiting for a move on abort even if the agent ignores its signal.
     *
     * @param agent - Player implementation to call.
     * @param color - Acting seat.
     * @param snapshot - Cloned state for the request.
     * @param ac - Turn-scoped cancellation controller.
     * @param moveIndex - Zero-based action number.
     * @param budget - Timeout in milliseconds, or null for no deadline.
     * @returns Promise of the agent's move, rejected on timeout, cancellation or agent failure.
     */
    private callWithAbort(
        agent: PlayerAgent,
        color: PlayerColor,
        snapshot: FinityGameState,
        ac: AbortController,
        moveIndex: number,
        budget: number | null,
    ): Promise<MoveAction> {
        return new Promise<MoveAction>((resolve, reject) => {
            /**
             * Reject the pending request with a timeout or cancellation error.
             *
             * @returns No value.
             */
            const rejectForAbort = () =>
                reject(
                    this.abortedByTimeout(ac)
                        ? new MoveTimeoutError(budget ?? 0)
                        : new MoveAbortedError(ac.signal.reason as AbortReason | undefined),
                );
            if (ac.signal.aborted) {
                rejectForAbort();
                return;
            }

            /**
             * Forward the turn signal's cancellation to the pending promise.
             *
             * @returns No value.
             */
            const onAbort = () => rejectForAbort();
            ac.signal.addEventListener('abort', onAbort, { once: true });
            agent.move(color, snapshot, { signal: ac.signal, moveIndex }).then(
                (m) => {
                    ac.signal.removeEventListener('abort', onAbort);
                    resolve(m);
                },
                (e) => {
                    ac.signal.removeEventListener('abort', onAbort);
                    reject(e);
                },
            );
        });
    }

    /**
     * Check structural membership in the engine's legal action list.
     *
     * @param color - Seat requesting the move.
     * @param move - Action returned by the agent.
     * @returns True when a matching action exists.
     */
    private isLegal(color: PlayerColor, move: MoveAction): boolean {
        return engineLegalMoves(this.state, color).some((m) => sameMove(m, move));
    }

    /**
     * Collect the assigned entries of the partial seat map.
     *
     * @returns Array of present agent instances.
     */
    private allAgents(): PlayerAgent[] {
        return Object.values(this.agents).filter((a): a is PlayerAgent => a != null);
    }

    /**
     * Deliver a timestamped action to each other seat's observer.
     *
     * @param color - Player who acted.
     * @param move - Accepted action.
     * @param moveIndex - Zero-based move number.
     * @returns No value.
     */
    private broadcastOpponentMove(color: PlayerColor, move: MoveAction, moveIndex: number): void {
        const recorded: RecordedMove = { move, color, timestamp: this.now(), moveIndex };
        for (const [c, agent] of Object.entries(this.agents)) {
            if (c !== color) agent?.onOpponentMove?.(recorded);
        }
    }

    /**
     * Assemble the final result, pause play, notify agents and finalize the recording.
     *
     * @returns No value.
     */
    private finishGame(): void {
        // Controller stop reasons take precedence over the engine outcome.
        const engineReason = this.state.endReason;
        const reason: GameResult['reason'] =
            this.stopReason
            ?? (engineReason === 'simultaneous_completion' ? 'path_complete' : engineReason)
            ?? (this.state.winners.length > 0 ? 'path_complete' : 'forced_draw');

        this.result = {
            winners: this.state.winners,
            reason,
            forfeitedBy: this.forfeitedBy ?? undefined,
            finalState: this.state,
            totalMoves: this.state.moveHistory.length,
            durationMs: this.now() - this.startedAt,
        };
        this.stopReason = null;
        this.forfeitedBy = null;

        this.setPlayMode('paused');
        for (const agent of this.allAgents()) agent.onGameEnd?.(this.result);
        this.recorder?.finalize(this.result);
        this.emit('game:over', this.result);
    }

    /**
     * Publish the current position to state subscribers.
     *
     * @returns No value.
     */
    private notifyState(): void {
        this.emit('state', this.state);
    }
}

/**
 * Compare the move type, station and both piece records.
 *
 * @param a - Legal reference action.
 * @param b - Submitted action.
 * @returns True if all action-defining fields match.
 */
function sameMove(a: MoveAction, b: MoveAction): boolean {
    return (
        a.type === b.type &&
        a.station === b.station &&
        samePiece(a.pieceToAdd, b.pieceToAdd) &&
        samePiece(a.pieceToRemove, b.pieceToRemove)
    );
}

/**
 * Compare optional pieces by shallow field equality.
 *
 * @param a - Expected piece.
 * @param b - Submitted piece.
 * @returns True when both values match or their piece fields are equal.
 */
function samePiece(a: unknown, b: unknown): boolean {
    if (a == null || b == null) return a === b;
    const x = a as Record<string, unknown>;
    const y = b as Record<string, unknown>;
    const keys = new Set([...Object.keys(x), ...Object.keys(y)]);
    for (const k of keys) if (x[k] !== y[k]) return false;
    return true;
}
