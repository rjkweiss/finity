/**
 * @file Bridge asynchronous turn requests and local human input, cancelling stale requests and
 * notifying controls.
 */

import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import {
    MoveAbortedError,
    type AbortReason,
    type MoveContext,
    type PlayerAgent,
} from './interface';

export class LocalHumanAgent implements PlayerAgent {
    readonly type = 'human-local' as const;
    readonly id: string;
    readonly label: string;
    readonly description = 'A human player using this device';
    readonly author = 'Finity';

    private pending: {
        /**
         * Settle the pending human turn with the UI's action.
         *
         * @param m - Completed move submitted by the input handler.
         * @returns No value.
         */
        resolve: (m: MoveAction) => void;
        /**
         * End the waiting turn with an error.
         *
         * @param e - Rejection reason for the pending promise.
         * @returns No value.
         */
        reject: (e: unknown) => void;
        color: PlayerColor;
        /**
         * Remove the active turn's abort listener.
         *
         * @returns No value.
         */
        detachAbort: () => void;
    } | null = null;

    /** Fired when this agent starts/stops awaiting input, so the UI can toggle
     *  move controls without polling. */
    private awaitingListeners = new Set<(awaiting: boolean) => void>();

    /**
     * Create a human seat without an outstanding request.
     *
     * @param opts - Optional agent identifier and display label.
     */
    constructor(opts: { id?: string; label?: string } = {}) {
        this.id = opts.id ?? 'human-local';
        this.label = opts.label ?? 'Local Human';
    }

    /**
     * Wait for one UI submission and cancel any superseded request.
     *
     * @param color - Player whose input is requested.
     * @param _state - Board supplied for interface compatibility. The UI handles selection.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise resolved by submitMove.
     * @throws Rejects with MoveAbortedError if the turn is cancelled or replaced.
     */
    move(color: PlayerColor, _state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        // Defensive: a well-behaved orchestrator never calls move() twice without the
        // first resolving, but if it does we cancel the stale turn rather than leak it.
        if (this.pending) {
            this.cancelPending(new MoveAbortedError({ kind: 'new-game' }));
        }

        return new Promise<MoveAction>((resolve, reject) => {
            if (ctx.signal.aborted) {
                reject(new MoveAbortedError(ctx.signal.reason as AbortReason | undefined));
                return;
            }

            /**
             * Reject the pending request with the signal's reason.
             *
             * @returns No value.
             */
            const onAbort = () => {
                this.cancelPending(new MoveAbortedError(ctx.signal.reason as AbortReason | undefined));
            };
            ctx.signal.addEventListener('abort', onAbort, { once: true });
            this.pending = {
                resolve,
                reject,
                color,
                /**
                 * Unsubscribe this request from the orchestrator's abort event.
                 *
                 * @returns No value.
                 */
                detachAbort: () => ctx.signal.removeEventListener('abort', onAbort),
            };
            this.emitAwaiting(true);
        });
    }

    /**
     * Deliver an action to the waiting seat without performing a legality check.
     *
     * @param move - Complete action selected by the UI.
     * @returns True if a pending request consumed the action.
     */
    submitMove(move: MoveAction): boolean {
        if (!this.pending) return false;
        const { resolve } = this.takePending();
        resolve(move);
        return true;
    }

    /**
     * Check whether a human move is outstanding.
     *
     * @returns True while a request awaits submission.
     */
    isAwaitingInput(): boolean {
        return this.pending !== null;
    }

    /**
     * Identify the seat expected to submit a move.
     *
     * @returns Waiting color, or null between requests.
     */
    awaitingColor(): PlayerColor | null {
        return this.pending?.color ?? null;
    }

    /**
     * Subscribe to input availability changes.
     *
     * @param fn - Callback receiving true when input is needed and false when the request closes.
     * @returns Function that removes this listener.
     */
    onAwaitingChange(fn: (awaiting: boolean) => void): () => void {
        this.awaitingListeners.add(fn);
        return () => this.awaitingListeners.delete(fn);
    }

    /**
     * Reject outstanding input and clear all availability listeners.
     *
     * @returns No value.
     */
    dispose(): void {
        if (this.pending) this.cancelPending(new MoveAbortedError({ kind: 'disposed' }));
        this.awaitingListeners.clear();
    }

    /**
     * Reject the waiting promise if one exists.
     *
     * @param err - Cancellation error to pass to the orchestrator.
     * @returns No value.
     */
    private cancelPending(err: MoveAbortedError): void {
        if (!this.pending) return;
        const { reject } = this.takePending();
        reject(err);
    }

    /**
     * Detach a known pending turn and notify the UI that input is closed.
     *
     * @returns The detached promise's resolve and reject callbacks.
     */
    private takePending(): {
        /**
         * Resolve the detached request.
         *
         * @param m - Submitted action.
         * @returns No value.
         */
        resolve: (m: MoveAction) => void;
        /**
         * Reject the detached request.
         *
         * @param e - Cancellation reason.
         * @returns No value.
         */
        reject: (e: unknown) => void
    } {
        const p = this.pending!;
        p.detachAbort();
        this.pending = null;
        this.emitAwaiting(false);
        return { resolve: p.resolve, reject: p.reject };
    }

    /**
     * Notify all registered availability listeners.
     *
     * @param awaiting - Whether a human action is now requested.
     * @returns No value.
     */
    private emitAwaiting(awaiting: boolean): void {
        for (const fn of this.awaitingListeners) fn(awaiting);
    }
}
