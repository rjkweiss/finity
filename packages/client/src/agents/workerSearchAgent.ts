/**
 * @file Run built-in decisions off the UI thread and terminate the worker on cancellation so
 * computation actually stops.
 */

import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import {
    MoveAbortedError,
    type AbortReason,
    type Difficulty,
    type MoveContext,
    type PlayerAgent,
} from '@finity/agents';
import type { WorkerRequest, WorkerResponse } from '../workers/searchProtocol';

export interface WorkerSearchAgentOptions {
    difficulty: Difficulty;
    playerCount: number;
    seed?: number;
    id?: string;
    label?: string;
}

/**
 * Start an independent module worker for play or inspection.
 *
 * @returns Fresh worker awaiting its first request.
 */
export function createSearchWorker() {
    return new Worker(new URL('../workers/search.worker.ts', import.meta.url), { type: 'module' });
}

export class WorkerSearchAgent implements PlayerAgent {
    readonly id: string;
    readonly label: string;
    readonly description = 'Built-in search AI running in a Web Worker (off the UI thread).';
    readonly author = 'built-in';
    readonly type = 'ai-builtin' as const;

    private readonly difficulty: Difficulty;
    private readonly playerCount: number;
    private readonly seed: number;

    private worker: Worker | null = null;
    private nextRequestId = 1;

    /**
     * Configure a search seat and defer worker creation until the first move.
     *
     * @param opts - Difficulty, table size and optional seed and identity.
     */
    constructor(opts: WorkerSearchAgentOptions) {
        this.difficulty = opts.difficulty;
        this.playerCount = opts.playerCount;
        this.seed = opts.seed ?? (Math.random() * 2 ** 32) >>> 0;
        this.id = opts.id ?? `ai-worker-${opts.difficulty}`;
        this.label = opts.label ?? { easy: 'Easy AI', medium: 'Medium AI', hard: 'Hard AI' }[opts.difficulty];
    }

    /**
     * Request one decision and ignore replies for other requests.
     *
     * @param color - Seat scheduled to act.
     * @param state - Position copied to the worker.
     * @param ctx - Zero-based move index and abort signal supplied by the orchestrator.
     * @returns Promise of the chosen action, rejected on abort, worker error or search failure.
     */
    move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction> {
        if (ctx.signal.aborted) {
            return Promise.reject(new MoveAbortedError(ctx.signal.reason as AbortReason | undefined));
        }
        const worker = this.ensureWorker();
        const requestId = this.nextRequestId++;

        return new Promise<MoveAction>((resolve, reject) => {

            /**
             * Detach this request's worker and abort listeners.
             *
             * @returns No value.
             */
            const cleanup = () => {
                worker.removeEventListener('message', onMessage);
                worker.removeEventListener('error', onError);
                ctx.signal.removeEventListener('abort', onAbort);
            };

            /**
             * Resolve or reject the pending decision on a matching response.
             *
             * @param e - Message carrying a typed worker response.
             * @returns No value.
             */
            const onMessage = (e: MessageEvent<WorkerResponse>) => {
                const msg = e.data;
                if (msg.kind === 'ready' || msg.kind === 'inspection' || msg.requestId !== requestId) return;
                cleanup();
                if (msg.kind === 'result') resolve(msg.move);
                else reject(new Error(`search worker: ${msg.message}`));
            };

            /**
             * Stop a failed worker and reject its current request.
             *
             * @param e - Worker error with diagnostic text.
             * @returns No value.
             */
            const onError = (e: ErrorEvent) => {
                cleanup();
                this.terminate();
                reject(new Error(`search worker crashed: ${e.message}`));
            };

            /**
             * Terminate ongoing search and reject with the turn's cancellation reason.
             *
             * @returns No value.
             */
            const onAbort = () => {
                cleanup();
                this.terminate(); // fresh worker spawns lazily on the next move
                reject(new MoveAbortedError(ctx.signal.reason as AbortReason | undefined));
            };

            worker.addEventListener('message', onMessage);
            worker.addEventListener('error', onError);
            ctx.signal.addEventListener('abort', onAbort, { once: true });

            const req: WorkerRequest = { kind: 'move', requestId, color, state, moveIndex: ctx.moveIndex };
            worker.postMessage(req);
        });
    }

    /**
     * Release the worker owned by this player.
     *
     * @returns No value.
     */
    dispose(): void {
        this.terminate();
    }

    /**
     * Initialize the search worker once per worker lifetime.
     *
     * @returns Existing worker or a replacement configured with the same seed and difficulty
     */
    private ensureWorker(): Worker {
        if (this.worker) return this.worker;
        const worker = createSearchWorker();
        const init: WorkerRequest = {
            kind: 'init',
            difficulty: this.difficulty,
            playerCount: this.playerCount,
            seed: this.seed,
        };
        worker.postMessage(init);
        this.worker = worker;
        return worker;
    }

    /**
     * Stop the worker and clear its reference to allow a fresh start.
     *
     * @returns No value.
     */
    private terminate(): void {
        this.worker?.terminate();
        this.worker = null;
    }
}
