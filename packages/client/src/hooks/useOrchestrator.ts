/**
 * @file Subscribe React to orchestrator events and coordinate one human input handler with the
 * active turn.
 */

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type { FinityGameState, GameResult, MoveAction, PlayerColor } from '@finity/engine';
import { LocalHumanAgent, type AbortReason } from '@finity/agents';
import type { GameOrchestrator, PlayMode } from '../orchestrator';
import { MoveInputHandler } from '../rendering/moveInputHandler';

export interface UseOrchestrator {
    state: FinityGameState;
    currentColor: PlayerColor;
    isOver: boolean;
    result: GameResult | null;
    playMode: PlayMode;
    /** True while a LocalHumanAgent is parked waiting for this device's input. */
    isAwaitingHumanInput: boolean;
    /** Legal actions for the current local human. Empty for other seats or a finished game. */
    legalMoves: MoveAction[];
    /** The bound input state machine (drives board affordances). */
    input: MoveInputHandler;
    controls: {
        /**
         * Resume automatic turn processing.
         *
         * @returns No value.
         */
        play: () => void;

        /**
         * Pause the turn loop after outstanding work.
         *
         * @returns No value.
         */
        pause: () => void;

        /**
         * Ask the controller to process one turn or pause a running loop.
         *
         * @returns No value.
         */
        step: () => void;

        /**
         * Restore the original position and clear the current result.
         *
         * @returns No value.
         */
        reset: () => void;

        /**
         * Signal a resignation to the pending turn.
         *
         * @param color - Color included in the abort reason.
         * @returns No value.
         */
        resign: (color: PlayerColor) => void;
    };
}

/**
 * Mirror state and control changes, including requests that leave the board unchanged.
 *
 * @param orch - Controller to observe for this render tree.
 * @returns Game snapshot, current human input handler and playback callbacks.
 */
export function useOrchestrator(orch: GameOrchestrator): UseOrchestrator {
    // A version counter bumped on every event that should re-render. getSnapshot returns
    // it (a primitive), so React's Object.is comparison reliably detects change — including
    // turn:start, which doesn't change the state object's identity.
    const versionRef = useRef(0);

    /**
     * Listen for board, mode, turn, outcome and error events.
     *
     * @param cb - React external-store change callback.
     * @returns Cleanup function removing all these listeners.
     */
    const subscribe = useCallback(
        (cb: () => void) => {

            /**
             * Advance the snapshot version and notify React.
             *
             * @returns No value.
             */
            const bump = () => {
                versionRef.current++;
                cb();
            };
            const unsubs = [
                orch.on('state', bump),
                orch.on('turn:start', bump),
                orch.on('turn:end', bump),
                orch.on('game:over', bump),
                orch.on('mode', bump),
                orch.on('error', bump),
            ];
            return () => unsubs.forEach((u) => u());
        },
        [orch],
    );

    useSyncExternalStore(subscribe, () => versionRef.current);

    // Read everything fresh each render from the canonical source.
    const state = orch.getState();
    const currentColor = orch.currentColor();
    const isOver = orch.isOver();
    const result = orch.getResult();
    const playMode = orch.getPlayMode();

    const currentAgent = orch.agentFor(currentColor);
    const human = currentAgent instanceof LocalHumanAgent ? currentAgent : null;
    const isAwaitingHumanInput = human?.isAwaitingInput() ?? false;
    const legalMoves = !isOver && human ? orch.legalMoves() : [];

    // MoveInputHandler mutates internally (refresh, category filter, disambiguation
    // phase). Those changes must re-render so the board highlights and disambiguation UI
    // stay in sync. useSyncExternalStore only fires on orchestrator events, so we add a
    // small force-render wired to the handler's onChange. forceRef keeps the closure
    // stable even though useMemo builds the handler once.
    const [, setTick] = useState(0);

    /**
     * Schedule a render after input state changes without a game event.
     *
     * @returns No value.
     */
    const forceRef = useRef<() => void>(() => {});
    forceRef.current = () => setTick((t) => t + 1);

    /**
     * Bind legal input submission to the active local human.
     *
     * @returns Input handler retained for the current orchestrator.
     */
    const input = useMemo(
        () =>
            new MoveInputHandler({
                /**
                 * Deliver an action to the player currently on the clock.
                 *
                 * @param move - Completed action from the selection handler.
                 * @returns True if a waiting local human accepted the move.
                 */
                submit: (move: MoveAction) => {
                    const c = orch.currentColor();
                    const a = orch.agentFor(c);
                    return a instanceof LocalHumanAgent ? a.submitMove(move) : false;
                },

                /**
                 * Request a render when highlights or selection phase change.
                 *
                 * @returns No value.
                 */
                onChange: () => forceRef.current(),
            }),
        [orch],
    );

    // Refresh the input handler when it becomes (or stops being) a human's turn.
    useEffect(() => {
        if (isAwaitingHumanInput) input.refresh(state, currentColor);
        else input.clear();
        // state identity changes per applied move, so the handler always sees fresh legal moves.
    }, [input, isAwaitingHumanInput, state, currentColor]);

    /**
     * Create stable callbacks for game control actions.
     *
     * @returns Controls bound to this orchestrator.
     */
    const controls = useMemo(
        () => ({
            /**
             * Start the automatic loop and leave errors to the controller's event stream.
             *
             * @returns No value.
             */
            play: () => { orch.play().catch(() => undefined); },

            /**
             * Request a pause after the current turn.
             *
             * @returns No value.
             */
            pause: () => orch.pause(),

            /**
             * Ask for one turn and let the controller report any failure.
             *
             * @returns No value.
             */
            step: () => { orch.step().catch(() => undefined); },

            /**
             * Restore the starting game and pause.
             *
             * @returns No value.
             */
            reset: () => orch.reset(),

            /**
             * Abort the active turn with a resignation reason.
             *
             * @param color - Color to include in the cancellation.
             * @returns No value.
             */
            resign: (color: PlayerColor) => orch.abortCurrentTurn({ kind: 'resign', color } as AbortReason),
        }),
        [orch],
    );

    return {
        state,
        currentColor,
        isOver,
        result,
        playMode,
        isAwaitingHumanInput,
        legalMoves,
        input,
        controls,
    };
}
