/**
 * @file Define the player lifecycle, per-turn context and error types used across agents and the
 * orchestrator.
 */

import type {
    FinityGameState,
    GameConfig,
    GameResult,
    MoveAction,
    RecordedMove,
    PlayerColor,
} from '@finity/engine';

export type AgentType =
    | 'human-local'
    | 'human-remote'
    | 'ai-builtin'
    | 'ai-custom'
    | 'ai-ml'
    | 'scripted';

/** Move index and cancellation channel for one request. */
export interface MoveContext {
    /** Aborts when the orchestrator no longer wants this move (timeout, resign,
     *  new game, undo). Agents that hold pending work MUST listen and clean up. */
    readonly signal: AbortSignal;
    /** Zero-based move index before the requested action. */
    readonly moveIndex: number;
}

export interface PlayerAgent {
    readonly id: string;
    readonly label: string;
    readonly description: string;
    readonly author: string;
    readonly type: AgentType;

    /**
     * Choose a legal action for the requested turn and honor cancellation.
     *
     * @param color - Color assigned to this agent.
     * @param state - Current position to treat as read-only.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of one engine move or a rejection if the turn cannot complete.
     */
    move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction>;

    /**
     * Initialize per-game state before play.
     *
     * @param config - Board size and ordered seats for the new game.
     * @returns No value.
     */
    onGameStart?(config: GameConfig): void;

    /**
     * Release or record per-game information after play.
     *
     * @param result - Final outcome, ranking information and terminal position.
     * @returns No value.
     */
    onGameEnd?(result: GameResult): void;

    /**
     * Observe an action by another player.
     *
     * @param move - Applied action, actor, index and timestamp.
     * @returns No value.
     */
    onOpponentMove?(move: RecordedMove): void;

    /**
     * Release pending work, listeners and resources owned by the agent.
     *
     * @returns No value.
     */
    dispose?(): void;
}

/**
 * Reason objects carried on AbortSignal.reason so listeners can tell apart
 *  "the human pressed resign" from "the AI ran out of time".
 */
export type AbortReason =
    | { kind: 'timeout' }
    | { kind: 'resign'; color: PlayerColor }
    | { kind: 'new-game' }
    | { kind: 'undo' }
    | { kind: 'disposed' };

export class MoveAbortedError extends Error {
    readonly reason: AbortReason | undefined;

    /**
     * Identify cancellation separately from illegal play and timeout.
     *
     * @param reason - Optional cause propagated by the orchestrator.
     */
    constructor(reason?: AbortReason) {
        super(`Move aborted${reason ? `: ${reason.kind}` : ''}`);
        this.name = 'MoveAbortedError';
        this.reason = reason;
    }
}

export class MoveTimeoutError extends Error {

    /**
     * Describe a turn that exceeded its allotted time.
     *
     * @param timeoutMs - Expired time allowance in milliseconds.
     */
    constructor(public readonly timeoutMs: number) {
        super(`Agent exceeded move timeout of ${timeoutMs}ms`);
        this.name = 'MoveTimeoutError';
    }
}

export class IllegalMoveError extends Error {

    /**
     * Describe an invalid action for the requested seat.
     *
     * @param color - Actor whose move failed validation.
     * @param move - Submitted action.
     * @param validationReason - Optional engine or orchestrator explanation.
     */
    constructor(
        public readonly color: PlayerColor,
        public readonly move: MoveAction,
        public readonly validationReason?: string,
    ) {
        super(`Illegal move by ${color}${validationReason ? `: ${validationReason}` : ''}`);
        this.name = 'IllegalMoveError';
    }
}
