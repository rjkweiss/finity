/**
 * @file Inspect a live or historical position in a separate worker and compare Medium and Hard
 * recommendations.
 */

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { DEFAULT_SEARCH_MS, type Inspection } from '@finity/agents';
import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { createSearchWorker } from '../agents/workerSearchAgent';
import { positionAt, type ViewIndex } from '../historyNav';
import type { GameOrchestrator } from '../orchestrator';
import type { WorkerRequest, WorkerResponse } from '../workers/searchProtocol';
import '../styles/AgentsView.css';

/**
 * Capitalize the seat color for display.
 *
 * @param c - Engine player color.
 * @returns Player label with an uppercase first letter.
 */
const label = (c: PlayerColor) => c.charAt(0).toUpperCase() + c.slice(1);

/**
 * Summarize an inspected action including its direction or location.
 *
 * @param m - Move from the legal list.
 * @returns Readable description for an action row.
 */
function describe(m: MoveAction) {
    const piece = m.pieceToAdd ?? m.pieceToRemove!;
    if (piece.type === 'ring') {
        const sizes = { s: 'small', m: 'medium', l: 'large' };
        return `Place ${sizes[piece.size]} ring · ${m.station}`;
    }
    if (piece.type === 'basePost') return 'Move base to ' + piece.toStation;
    if (piece.type === 'blocker') return m.pieceToAdd && m.pieceToRemove
        ? `Move blocker · slot ${m.pieceToRemove.slotId} → ${piece.slotId}` : 'Remove blocker · slot ' + piece.slotId;
    const verb = m.type === 'replace' ? 'Reverse' : m.type === 'place' ? 'Place' : 'Remove';
    const color = piece.color === 'b' ? 'black' : 'white';
    return `${verb} ${color} arrow · ${piece.fromStation} → ${piece.toStation} · slot ${piece.slotId}`;
}

const ideas = {
    open: 'Approach the shared station through the outside ring.',
    pair: 'Complete the pair of arrows protecting the outside link.',
    grow: 'Build a second ring on the outside station.',
    'pivot-out': 'Move to the outside stack after an interrupted transfer.',
    'pivot-home': 'Use the outside post to rebuild at home.',
    reach: 'Create a return path to an inner ring before moving the post.',
    seize: 'Use the return path to move the post onto a neighboring stack.',
    recover: 'Repair the link back to an inner ring.',
    dislodge: 'Cut an incoming arrow to detach opposing rings.',
    lock: 'Pair the arrows to protect the connection between the two stations.',
};

/**
 * Show a single search decision with its alternatives and supporting evidence.
 *
 * @param props - Display name and one result from the comparison.
 * @returns Recommendation panel.
 */
function Decision({ name, result }: {
    name: string; result: NonNullable<Inspection['comparison']>['hard'];
}) {
    const { stats: s, proofReplies, avoidedReplies, rescue, response } = result;
    const multi = result.algorithm === 'mcts';
    const note = s.stop === 'win' ? 'The engine confirms an immediate win.'
        : proofReplies ? `Every one of ${proofReplies} replies allows a finish by the next turn.`
            : rescue ? `The earlier choice allowed ${describe(rescue.attack)}. All ${rescue.replies} defenses then lost. The new move has no guaranteed result.`
                : avoidedReplies ? `Changed the leading move after checking ${avoidedReplies} losing replies.`
                    : s.stop === 'opening' ? 'Matched the tested opening response.'
                        : s.stop === 'forced' ? 'The position has a forced move.'
                            : !multi
                                ? `${s.depth} completed plies · ${s.nodes.toLocaleString()} nodes · ${s.cutoffs.toLocaleString()} cutoffs`
                                : `${s.iterations.toLocaleString()} simulations · ${s.rootMovesVisited} first moves · ${s.depth} plies at deepest`;
    return <section className="decision">
        <h3>{name}<small>{Math.round(s.elapsedMs).toLocaleString()} ms</small></h3>
        <strong>{describe(result.move)}</strong>
        <p>{note}</p>
        <p>Graph rank {result.graphRank} of {s.legalMoves}
            {s.graph && ` · ${s.graph.evaluations.toLocaleString()} graph evaluation${s.graph.evaluations === 1 ? '' : 's'}`}</p>
        {response &&
            <details>
                <summary>{response.source === 'bridge' ? 'Return bridge' : response.source === 'pivot' ? 'Rebuild at home' : 'Opening advice'} · {response.taken ? 'played' : 'passed over'}</summary>
                <p>{ideas[response.idea]} {describe(response.move)}.</p>
                <p>{response.source === 'bridge' ? 'The bridge rule' : response.source === 'pivot' ? 'The recovery rule' : response.source} proposed this move.
                    {response.endorsedBy && ` ${response.endorsedBy} favored the same move group.`}
                    {' '}The move ranked {response.graphRank} on the main graph and {response.rank} after tactical ordering.
                    Hard added {response.boost} to its starting priority. The tree could still choose another move.</p>
            </details>}
        {result.alternatives.length > 1 &&
            <details>
                <summary>Inspect the shortlist</summary>
                <table>
                    <thead><tr><th>Candidate</th><th>Graph rank</th>
                        <th>{multi ? 'Visits' : 'Bound'}</th><th>{multi ? 'Reward' : 'Score'}</th></tr></thead>
                    <tbody>{result.alternatives.map((a, i) => (
                        <tr key={i}><td>{describe(a.move)}</td><td>{a.graphRank}</td>
                            <td>{a.visits ?? a.bound}</td><td>{a.score.toFixed(3)}</td></tr>
                    ))}</tbody>
                </table>
                <p>Graph rank shows Hard’s raw ordering for comparison. Medium does not use it.
                    {multi ? ' Reward averages the moving seat’s utility, including later places. A safety check can override the visit leader.'
                        : ' Scores are from the searched branches. An upper bound means the actual score can be lower.'}</p>
            </details>}
    </section>;
}

/**
 * Request graph predictions and let the viewer compare searches on the same board.
 *
 * @param props - State to analyze without changing live play.
 * @returns Loading, error, completion or analysis content.
 */
function Inspector({ state }: { state: FinityGameState }) {
    const [report, setReport] = useState<Inspection>();
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const worker = useRef<Worker | null>(null);
    const over = state.playStatus !== 'playing' ||
        state.winners.length + state.defaulted.length >= state.config.playerColors.length - 1;
    useEffect(() => {
        setBusy(false);
        setReport(undefined);
        setError('');
        if (over) return;
        if (typeof Worker === 'undefined') {
            setError('The position inspector needs a browser with Web Worker support.');
            return;
        }
        let instance: Worker;
        try {
            instance = createSearchWorker();
        } catch {
            setError('This browser could not start the analysis worker.');
            return;
        }
        worker.current = instance;

        /**
         * Accept inspection reports and errors only from the current worker.
         *
         * @param event - Event containing the worker's response data.
         * @returns No value.
         */
        instance.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
            if (worker.current !== instance) return;
            if (data.kind === 'error') setError(data.message);
            if (data.kind === 'inspection') setReport(data.report);
            setBusy(false);
        };

        /**
         * Stop the busy indicator and show a retry message for the active worker.
         *
         * @returns No value.
         */
        instance.onerror = () => {
            if (worker.current !== instance) return;
            setError('The analysis worker stopped. Reopen Agents to try again.');
            setBusy(false);
        };
        instance.postMessage({ kind: 'inspect', requestId: 1, state, compare: false } satisfies WorkerRequest);
        return () => {
            worker.current = null;
            instance.terminate();
        };
    }, [over, state]);

    /**
     * Request both searches once the initial report is available.
     *
     * @returns No value.
     */
    function compare() {
        if (!worker.current || busy || !report) return;
        setBusy(true);
        worker.current.postMessage({ kind: 'inspect', requestId: 2, state, compare: true } satisfies WorkerRequest);
    }

    if (over) return <p>Game complete. Step back to inspect a turn before the finish.</p>;
    if (error) return <p role="alert">{error}</p>;
    if (!report) return <p role="status">Reading the station graph…</p>;
    const { actor, comparison } = report;
    const multi = state.config.playerColors.length > 2;
    const method = multi ? 'multiplayer Monte Carlo tree search' : 'iterative-deepening minimax';
    return <>
        <div className="agents-intro">
            <div>
                <h2>Move {state.moveHistory.length + 1} · {label(actor)} to play</h2>
                <p>{report.legal} legal moves · {report.seats.length} players · Model {report.model}{report.responder && ' · G3 response'}</p>
            </div>
            <div className="agent-pattern" aria-label={state.pathPattern.join('')}>
                {state.pathPattern.map((c, i) => <i key={i} className={c} />)}
            </div>
        </div>
        <div className="agents-grid">
            <section>
                <h3>Graph estimate</h3>
                <p>Estimated share of {state.winners.length ? 'the next place' : 'first place'} before search. Draws split credit.</p>
                {report.seats.filter(p => p.active).map(p => <div className="seat-estimate" key={p.color}>
                    <strong>{label(p.color)}</strong>
                    <div>
                        <div className="estimate-track"><div className={p.color} style={{ width: `${100 * p.share}%` }} /></div>
                        <small>Base {p.base} · {p.rings} rings outside C · {p.safe} protected</small>
                    </div>
                    <strong>{(100 * p.share).toFixed(1)}%</strong>
                </div>)}
                {state.winners.length > 0 && <p>Estimates are less reliable after first place is decided.</p>}
            </section>
            <section>
                <h3>Top suggestions before search</h3>
                <p>{report.responder
                    ? 'G1 ranks the legal moves here. With different first indicators, G3 can suggest an outside opening or a recovery move through this player’s 28th turn.'
                    : 'The graph ranks the legal moves. Search and safety checks can change the choice.'}</p>
                <ol>{report.suggestions.map((m, i) => <li key={i}>{describe(m)}</li>)}</ol>
            </section>
        </div>
        <div className="agents-compare">
            <div>
                <h3>Compare Medium and Hard</h3>
                <p>At this table both use {method}. Hard uses the graph to order moves and evaluate positions.</p>
            </div>
            <button disabled={busy} onClick={compare}>{busy ? 'Searching…' : comparison ? 'Compare again' : 'Compare moves'}</button>
        </div>
        <div role="status">
            {busy ? <p>Searching the same position once for each agent…</p> : comparison &&
                <div className="agents-grid">
                    <Decision name="Medium AI" result={comparison.medium} />
                    <Decision name="Hard AI" result={comparison.hard} />
                </div>}
        </div>
        <p className="agents-note">Each agent gets a {DEFAULT_SEARCH_MS / 1000}-second target. Timing can change the recommendations.
            Comparing leaves the game untouched. Use the history controls to explore earlier turns.</p>
    </>;
}

/**
 * Subscribe to game changes and inspect the requested position.
 *
 * @param props - Game orchestrator and selected move count, null for live play.
 * @returns Analysis page with a live or history indicator.
 */
export default function AgentsView({ orchestrator, viewIndex }: {
    orchestrator: GameOrchestrator; viewIndex: ViewIndex;
}) {
    /**
     * Register a state listener for React's external store.
     *
     * @param notify - Callback to notify after a game state change.
     * @returns Unsubscribe function.
     */
    const subscribe = useCallback((notify: () => void) => orchestrator.on('state', notify), [orchestrator]);
    const live = useSyncExternalStore(subscribe, () => orchestrator.getState());

    /**
     * Resolve the position shown in the inspector.
     *
     * @returns Live state or the replayed history prefix.
     */
    const state = useMemo(() => viewIndex === null ? live :
        positionAt(orchestrator.getInitialState(), live.moveHistory, viewIndex), [live, viewIndex, orchestrator]);
    return <article className="agents-inspector">
        <header>
            <strong>Position analysis</strong>
            <span>{viewIndex === null ? 'Current board' : `History · ${viewIndex} of ${live.moveHistory.length} moves`}</span>
        </header>
        <Inspector state={state} />
        <footer>Hard learned from bot games and self-play. Analysis stays on this device and does not update the model.</footer>
    </article>;
}
