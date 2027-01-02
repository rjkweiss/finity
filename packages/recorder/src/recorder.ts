/**
 * @file Capture the orchestrator's opening state, applied moves and optional final result as version
 * 1 game records.
 */

import type {
    AgentInfo,
    FinityGameState,
    GameRecord,
    GameResult,
    MoveAction,
    PlayerColor,
    RecordedMove,
} from '@finity/engine';
import type { PlayerAgent } from '@finity/agents';

/** Structural twin of the client orchestrator's seat map (Partial: only seated
 *  colors are present). Declared here so the recorder never imports from client. */
export type SeatMap = Partial<Record<PlayerColor, PlayerAgent>>;

/**
 * Select the agent fields persisted in a replay.
 *
 * @param agent - Player assigned to a seat.
 * @returns ID, type, label and author without executable behavior.
 */
export function agentInfoFrom(agent: PlayerAgent): AgentInfo {
    return { id: agent.id, type: agent.type, label: agent.label, author: agent.author };
}

/**
 * Map occupied seats to replay metadata.
 *
 * @param agents - Potentially partial color-to-player mapping.
 * @returns Agent descriptions keyed by the colors present at the table.
 */
export function agentInfoMap(agents: SeatMap): Record<PlayerColor, AgentInfo> {
    const out = {} as Record<PlayerColor, AgentInfo>;
    for (const [color, agent] of Object.entries(agents)) {
        if (agent) out[color as PlayerColor] = agentInfoFrom(agent);
    }
    return out;
}

/**
 * Generate an identifier at the start of a recording.
 *
 * @returns A UUID when available, otherwise a time-based ID with a random suffix.
 */
function newGameId(): string {
    const c = globalThis.crypto as Crypto | undefined;
    if (c?.randomUUID) return c.randomUUID();
    return `game-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export interface GameRecorderOptions {
    /** Who is seated where — persisted verbatim into the record. */
    agents: Record<PlayerColor, AgentInfo>;
    /** Provide to pin the id (e.g. round-trip tests); otherwise a fresh id is
     *  generated on every begin(). */
    gameId?: string;
    /** Merged into record.metadata (alongside source: 'live'). */
    metadata?: Record<string, unknown>;

    /**
     * Supply a clock for deterministic recording.
     *
     * @returns Timestamp in milliseconds since the Unix epoch.
     */
    now?: () => number; // injectable clock for deterministic tests
}

export class GameRecorder {
    private readonly agents: Record<PlayerColor, AgentInfo>;
    private readonly pinnedGameId?: string;
    private readonly metadata?: Record<string, unknown>;

    /**
     * Read the clock chosen at construction.
     *
     * @returns Timestamp in milliseconds since the Unix epoch.
     */
    private readonly now: () => number;

    private gameId = '';
    private startedAt = 0;
    private initialState: FinityGameState | null = null;
    private moves: RecordedMove[] = [];
    private result: GameResult | null = null;

    /**
     * Configure seat metadata and the clock for subsequent recordings.
     *
     * @param opts - Agent descriptions, optional fixed ID, metadata and time source.
     */
    constructor(opts: GameRecorderOptions) {
        this.agents = opts.agents;
        this.pinnedGameId = opts.gameId;
        this.metadata = opts.metadata;
        this.now = opts.now ?? (() => Date.now());
    }

    /**
     * Discard the previous recording and deep-copy the new opening position.
     *
     * @param initialState - Game state before the recorder's first move.
     * @returns No value.
     */
    begin(initialState: FinityGameState): void {
        this.gameId = this.pinnedGameId ?? newGameId();
        this.startedAt = this.now();
        this.initialState = structuredClone(initialState);
        this.moves = [];
        this.result = null;
    }

    /**
     * Append a cloned action with a local index and timestamp after begin has run.
     *
     * @param move - Action already applied by the orchestrator.
     * @param color - Acting player.
     * @param _state - Post-move state accepted for the orchestrator contract and otherwise unused.
     * @returns No value.
     */
    recordMove(move: MoveAction, color: PlayerColor, _state: FinityGameState): void {
        if (!this.initialState) return; // begin() not called — nothing to attach to
        this.moves.push({
            move: structuredClone(move),
            color,
            timestamp: this.now(),
            moveIndex: this.moves.length,
        });
    }

    /**
     * Attach the supplied game result to subsequent snapshots.
     *
     * @param result - Completed game outcome, retained by reference.
     * @returns No value.
     */
    finalize(result: GameResult): void {
        this.result = result;
    }

    /**
     * Snapshot the opening and moves. Agent metadata and the result remain shared.
     *
     * @returns Null before begin, otherwise a record whose result stays null until finalize.
     */
    toRecord(): GameRecord | null {
        if (!this.initialState) return null;
        return {
            version: 1,
            gameId: this.gameId,
            timestamp: this.startedAt,
            config: structuredClone(this.initialState.config),
            pathPattern: this.initialState.pathPattern.slice(),
            initialState: structuredClone(this.initialState),
            agents: this.agents,
            moves: this.moves.map((m) => structuredClone(m)),
            result: this.result,
            metadata: { source: 'live', ...(this.metadata ?? {}) },
        };
    }
}
