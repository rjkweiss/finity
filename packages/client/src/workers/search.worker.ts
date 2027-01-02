/**
 * @file Serve built-in move and inspection requests in a dedicated worker. The main thread cancels
 * synchronous search by terminating this worker.
 */

import { createBuiltinAgent, inspectPosition, type PlayerAgent } from '@finity/agents';
import type { WorkerRequest, WorkerResponse } from './searchProtocol';

// Minimal structural typing keeps this file compiling under the client's DOM lib
// without pulling in the conflicting "webworker" lib.
type WorkerScope = {
    /**
     * Receive a typed request from the owning page.
     *
     * @param e - Incoming worker event.
     * @returns No value.
     */
    onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null;

    /**
     * Post a typed response to the owning page.
     *
     * @param msg - Readiness, result, inspection or error message.
     * @returns No value.
     */
    postMessage: (msg: WorkerResponse) => void;
};
const scope = self as unknown as WorkerScope;

let agent: PlayerAgent | null = null;

/**
 * Dispatch an incoming worker message without blocking event delivery on its promise.
 *
 * @param e - Message event carrying a worker request.
 * @returns No value.
 */
scope.onmessage = (e) => {
    void handle(e.data);
};

/**
 * Initialize the persistent player, inspect a position or request one move.
 *
 * @param msg - Typed command from the main thread.
 * @returns Promise resolving after posting the result or a request error. Initialization failures
 *   reject.
 */
async function handle(msg: WorkerRequest): Promise<void> {
    if (msg.kind === 'init') {
        agent = createBuiltinAgent(msg.difficulty, msg.playerCount, msg.seed);
        scope.postMessage({ kind: 'ready' });
        return;
    }

    try {
        if (msg.kind === 'inspect') {
            const report = inspectPosition(msg.state, msg.compare);
            scope.postMessage({ kind: 'inspection', requestId: msg.requestId, report });
            return;
        }
        if (!agent) throw new Error('worker received "move" before "init"');
        // Signal is inert by design (see header comment); budgets inside the agent
        // (timeMs / maxDepth / iterations) bound the search.
        const ac = new AbortController();
        const move = await agent.move(msg.color, msg.state, {
            signal: ac.signal,
            moveIndex: msg.moveIndex,
        });
        scope.postMessage({ kind: 'result', requestId: msg.requestId, move });
    } catch (err) {
        scope.postMessage({
            kind: 'error',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : String(err),
        });
    }
}
