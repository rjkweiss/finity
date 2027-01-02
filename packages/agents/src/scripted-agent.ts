/**
 * @file Play a supplied action sequence with optional delays and explicit behavior when the script
 * runs out.
 */

import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { MoveAbortedError, type AbortReason, type MoveContext, type PlayerAgent } from './interface';

export interface ScriptedAgentOptions {
    id?: string;
    label?: string;
    /** Optional artificial delay per move (ms), to exercise async paths/timeouts. */
    delayMs?: number;
    /** What to do when the script runs out. 'throw' (default) surfaces test bugs;
     *  'hang' returns a never-resolving promise (useful to test timeouts). */
    onExhausted?: 'throw' | 'hang';
}

export class ScriptedAgent implements PlayerAgent {
    readonly type = 'scripted' as const;
    readonly id: string;
    readonly label: string;
    readonly description = 'Plays a predetermined sequence of moves';
    readonly author = 'Finity (test)';

    private readonly moves: readonly MoveAction[];
    private readonly delayMs: number;
    private readonly onExhausted: 'throw' | 'hang';
    private cursor = 0;

    /**
     * Start a script at its first move.
     *
     * @param moves - Ordered actions, retained by reference.
     * @param opts - Identity, delay in milliseconds and exhaustion behavior.
     */
    constructor(moves: readonly MoveAction[], opts: ScriptedAgentOptions = {}) {
        this.moves = moves;
        this.id = opts.id ?? 'scripted';
        this.label = opts.label ?? 'Scripted';
        this.delayMs = opts.delayMs ?? 0;
        this.onExhausted = opts.onExhausted ?? 'throw';
    }

    /**
     * Count actions left in the script.
     *
     * @returns Sequence length minus actions already returned.
     */
    get remaining(): number {
        return this.moves.length - this.cursor;
    }

    /**
     * Consume the next scripted action after the optional delay.
     *
     * @param _color - Seat supplied by the caller and ignored by the script.
     * @param _state - Position supplied by the caller and ignored by the script.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the next move. On exhaustion it rejects or stays pending as configured.
     */
    async move(_color: PlayerColor, _state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        throwIfAborted(ctx.signal);

        if (this.delayMs > 0) {
            await delay(this.delayMs, ctx.signal);
        }

        if (this.cursor >= this.moves.length) {
            if (this.onExhausted === 'hang') {
                return new Promise<MoveAction>(() => {
                    /* never resolves — lets a test drive the timeout path */
                });
            }
            throw new Error(
                `ScriptedAgent "${this.id}" exhausted: asked for move ${this.cursor + 1} of ${this.moves.length}`,
            );
        }

        return this.moves[this.cursor++];
    }
}

/**
 * Stop before consuming a scripted action.
 *
 * @param signal - Optional signal for cancelling this search or operation.
 * @returns No value.
 * @throws MoveAbortedError when already cancelled.
 */
function throwIfAborted(signal: AbortSignal): void {
    if (signal.aborted) {
        throw new MoveAbortedError(signal.reason as AbortReason | undefined);
    }
}

/**
 * Wait for the configured pause while listening for cancellation.
 *
 * @param ms - Delay in milliseconds.
 * @param signal - Optional signal for cancelling this search or operation.
 * @returns Promise resolving after the delay or rejecting on abort.
 */
function delay(ms: number, signal: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
        const t = setTimeout(() => {
            signal.removeEventListener('abort', onAbort);
            resolve();
        }, ms);

        /**
         * Clear the pending timer and reject the delay promise.
         *
         * @returns No value.
         */
        const onAbort = () => {
            clearTimeout(t);
            reject(new MoveAbortedError(signal.reason as AbortReason | undefined));
        };
        signal.addEventListener('abort', onAbort, { once: true });
    });
}
