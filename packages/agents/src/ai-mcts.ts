/**
 * @file Search three- and four-player positions with per-seat utilities, seeded rollouts and
 * optional tactical verification.
 */

import { seededRng } from './ai-common';
import { SearchAgent, type AgentOptions } from './search/agent';
import { applyMove, possibleMoves, START_STATIONS, type StationName } from '@finity/engine';
import type { FinityGameState, MoveAction } from '@finity/engine';
import {
    Budget, checkRange, concedes, Node, repetitionRisk, settled, STOP,
    type SearchGuide, type SearchOptions, type SearchResult,
} from './search/common';
import { candidateWin, canFinish, findWin, order, type Choice } from './search/policy';
import { utilities, raceStrength } from './search/utility';
import { index, kind } from './search/routes';
import { allRepliesLose, dangerAfter, defenseWitness } from './search/intervene';
import type { Evaluation } from './search/evaluate';

export type MctsOptions = Pick<SearchOptions,
    'timeMs' | 'signal' | 'weights' | 'openingStations' | 'contestedReply' | 'recontestPair' | 'secondSeatReply' |
    'avoidVoids' | 'coverThreats' | 'verifyDefense' | 'scoreReplies' | 'iterations' | 'seed' |
    'rootWidening' | 'replyWidening' | 'exploration' | 'rolloutPlies'>;
export type MctsResult = SearchResult<'mcts'>;

export class MCTSAgent extends SearchAgent {
    readonly description = 'Three- and four-player Monte Carlo tree search with one utility per seat.';

    /**
     * Set table-search limits and player identity.
     *
     * @param options - MCTS budget, sampling and display overrides.
     */
    constructor(private readonly options: AgentOptions<MctsOptions> = {}) {
        super(options.id ?? 'ai-mcts', options.label ?? 'MCTS');
    }

    /**
     * Run the configured multiplayer search for one turn.
     *
     * @param state - Current game position.
     * @param signal - Optional signal for cancelling this search or operation.
     * @returns Tree-search result with a selected action and diagnostics.
     */
    protected search(state: FinityGameState, signal: AbortSignal) {
        return mcts(state, { ...this.options, signal });
    }
}

export const DEFAULT_CONTESTED_REPLY: NonNullable<SearchOptions['contestedReply']> = 'cut';

interface Tree {
    node: Node;
    visits: number;
    totals: number[];
    edges: Edge[];
    choices?: Choice[];
    cursor: number;
    checked?: Set<Choice>;
    unavoidable?: boolean;
}

interface Edge {
    choice: Choice;
    prior: number;
    child: Tree;
}

/**
 * Create an unvisited tree node with one zero total per player.
 *
 * @param node - Search node containing the position and shared budget.
 * @returns Empty expansion state for the supplied position.
 */
function leaf(node: Node): Tree {
    return { node, visits: 0, totals: node.state.config.playerColors.map(() => 0), edges: [], cursor: 0 };
}

/**
 * Cache a verified winning move when possible, otherwise order the legal alternatives.
 *
 * @param t - Tree node whose choice cache may be populated.
 * @returns The node's priority-ordered choices.
 */
function actions(t: Tree): Choice[] {
    if (t.choices) return t.choices;
    const e = t.node.eval;
    const a = e.seats[t.node.state.turnIndex];
    if (canFinish(a)) {
        const move = findWin(e, undefined, t.node.clock.check);
        if (move) {
            return t.choices = [{ move, finish: true, priority: 10, cut: 0, group: -1 }];
        }
    }
    const choices = order(e);
    const { state, clock } = t.node;
    return t.choices = clock.guide?.order(e, choices, state.moveHistory.length - clock.root.moveHistory.length) ?? choices;
}

/**
 * Choose an expanded child using the actor's utility and a prior-weighted exploration bonus.
 *
 * @param t - Visited node with explored children.
 * @param exploration - Scale of the exploration bonus.
 * @param firstDecided - Whether first place has been decided, reducing exploration.
 * @returns Edge with the largest selection score.
 */
function select(t: Tree, exploration: number, firstDecided: boolean): Edge {
    const actor = t.node.state.turnIndex;
    const mass = t.edges.reduce((v, edge) => v + edge.prior, 0);
    const scale = (firstDecided ? 0.17 : 1) * exploration * Math.sqrt(t.visits) / mass;
    let best = -Infinity, selected = t.edges[0];
    for (const edge of t.edges) {
        const child = edge.child;
        const q = child.totals[actor] / child.visits;
        const value = q + scale * edge.prior / (1 + child.visits);
        if (value > best) {
            best = value;
            selected = edge;
        }
    }
    return selected;
}

/**
 * Roll forward among high-priority actions and check for a win at the horizon.
 *
 * @param t - Starting leaf.
 * @param plies - Maximum sampled half-moves before the final check.
 * @param rng - Seeded source of fractions in [0, 1).
 * @param done - Predicate that ends simulation at a settled or already scored position.
 * @returns Utility vector indexed by the original seats.
 */
function simulate(t: Tree, plies: number, rng: () => number, done: (s: FinityGameState) => boolean) {
    const clock = t.node.clock;
    let node = t.node;
    for (let step = 0; step < plies && !done(node.state); step++) {
        clock.check();
        const choices = step === 0 ? actions(t) : actions(leaf(node));
        if (!choices.length) break;
        const short = choices.slice(0, 6);
        const weights = short.map(c => Math.exp((c.priority - choices[0].priority) / 0.68));
        let x = rng() * weights.reduce((a, b) => a + b, 0);
        let choice = short[0];
        for (let i = 0; i < weights.length; i++) {
            x -= weights[i];
            if (x <= 0) { choice = short[i]; break; }
        }
        node = step === 0 ? node.play(choice) : new Node(applyMove(node.state, choice.move), clock);
    }
    // A one-move win at the horizon should outrank an attractive static score.
    if (!done(node.state)) {
        const a = node.eval.seats[node.state.turnIndex];
        if (canFinish(a)) {
            const win = findWin(node.eval, undefined, clock.check);
            if (win) node = new Node(applyMove(node.state, win), clock);
        }
    }
    return utilities(clock.root, node.state, () => node.eval, clock.guide);
}

/**
 * Reorder up to ten replies by their value to the next player and demote the tail.
 *
 * @param t - Root child whose cached choices to update.
 * @returns No value.
 */
function scoreReplies(t: Tree) {
    const choices = actions(t);
    if (choices.length < 2) return;
    const { state, clock } = t.node;
    const active = state.turnIndex;
    const head = choices.slice(0, 10).map(choice => {
        clock.check();
        const child = t.node.play(choice);
        const reward = utilities(state, child.state, () => child.eval, clock.guide)[active];
        return { ...choice, priority: 11 * reward };
    });
    head.sort((a, b) => b.priority - a.priority);
    const floor = Math.min(head[head.length - 1].priority, head[0].priority - 4);
    t.choices = head.concat(choices.slice(head.length).map(c => ({ ...c, priority: floor })));
}

/**
 * Discourage recent base shuttles and repeated repairs.
 *
 * @param s - Position with the actor's move history.
 * @param m - Proposed action to compare with recent turns.
 * @returns Nonnegative deduction from the move prior.
 */
function retryCost(s: FinityGameState, m: MoveAction) {
    const add = m.pieceToAdd;
    if (!add) return 0;
    // When all four seats are active, three opponents may have changed the
    // board between repairs. Keep the base penalty but let search price repairs.
    if (add.type !== 'basePost' && s.config.playerColors.length - s.winners.length - s.defaulted.length === 4) return 0;
    let played = 0, repeats = 0;
    for (let i = s.moveHistory.length - 1; i >= 0 && played < 6; i--) {
        const turn = s.moveHistory[i];
        if (turn.color !== s.config.playerColors[s.turnIndex]) continue;
        played++;
        const x = turn.move.pieceToAdd;
        if (add.type === 'basePost' && x?.type === 'basePost' && x.toStation === add.toStation && played <= 3) return 0.85;
        if (add.type === 'arrow' && x?.type === 'arrow' && x.fromStation === add.fromStation &&
            x.toStation === add.toStation && x.color === add.color) repeats++;
        if (add.type === 'blocker' && x?.type === 'blocker' && x.slotId === add.slotId) repeats++;
        if (add.type === 'ring' && x?.type === 'ring' && x.size === add.size && turn.move.station === m.station) repeats++;
    }
    return Math.max(0, repeats - 1) * 1.25;
}

/**
 * Bias early four-player play toward secure stacks and contested approaches.
 *
 * @param e - Evaluation of the current position.
 * @param move - Candidate opening action.
 * @param reply - Response to a contested hub, defaulting to a cut.
 * @returns Opening priority bonus, zero outside the applicable patterns.
 */
export function stationPreference(e: Evaluation, move: MoveAction,
    reply: SearchOptions['contestedReply'] = DEFAULT_CONTESTED_REPLY): number {
    const { state: s, present, controller } = e.position;
    if (s.config.boardSize !== 4 || s.moveHistory.length >= 28 || s.winners.length || s.defaulted.length) return 0;
    const me = e.seats[s.turnIndex].player;
    const start = START_STATIONS[4][s.turnIndex];
    if (me.count > 2 || me.base !== start) return 0;
    const hub = start === 'NW' || start === 'NE' ? 'N' : 'S';
    const holder = controller[index[hub]];
    // NW and NE compete for N, SE and SW compete for S. After the neighboring
    // player places a small ring first, contest it before the bridge is paired.
    const peer = s.turnIndex ^ 1;
    if (reply !== 'outside' && s.moveHistory.length >= 4 && s.moveHistory.length < 8 &&
        !me.count && holder === s.config.playerColors[peer]) {
        const other = kind(START_STATIONS[4][peer], hub, s.pathPattern[0]);
        if (present[kind(start, hub, s.pathPattern[0])] && present[other] && !present[other ^ 1]) {
            if (reply === 'ring') return move.pieceToAdd?.type === 'ring' && move.station === hub ? 6 : 0;
            const removed = move.pieceToRemove;
            return removed?.type === 'arrow' &&
                kind(removed.fromStation, removed.toStation, removed.color) === other ? 6 : 0;
        }
    }
    // An opposing high point can remove the incoming bridge even if paired.
    const target = holder && holder !== me.color ? ('F' + start) as StationName : hub;
    const k = kind(start, target, s.pathPattern[0]);
    const add = move.pieceToAdd;
    if (!present[k]) {
        return !me.count && add?.type === 'arrow' && kind(add.fromStation, add.toStation, add.color) === k ? 4 : 0;
    }
    if (add?.type === 'ring' && move.station === target) {
        const contested = e.seats.some((a, i) => i !== s.turnIndex && (a.reachable & (1 << index[hub])));
        if (target === hub && contested && !me.count) return 5;
        if (present[k ^ 1]) return me.count < 2 ? 2.3 : 0.9;
    }
    if (!present[k ^ 1] && move.type === 'place' && add?.type === 'arrow'
        && kind(add.fromStation, add.toStation, add.color) === (k ^ 1)) return 2;
    return 0;
}

/**
 * Recognize an early three-player race for independent stacks.
 *
 * @param s - Board after the opening action.
 * @param move - Proposed second-seat move.
 * @returns Bonus for the eligible NE-to-SE answer, otherwise zero.
 */
export function secondSeatPreference(s: FinityGameState, move: MoveAction): number {
    if (s.config.boardSize !== 3 || s.turnIndex !== 1 || s.moveHistory.length !== 1 ||
        s.winners.length || s.defaulted.length) return 0;
    const first = s.moveHistory[0].move.pieceToAdd;
    if (first?.type !== 'arrow' || first.fromStation !== 'NW' || first.color !== s.pathPattern[0] ||
        (first.toStation !== 'N' && first.toStation !== 'SW')) return 0;
    const a = move.pieceToAdd;
    return a?.type === 'arrow' && a.fromStation === 'NE' && a.toStation === 'SE' &&
        a.color === s.pathPattern[0] ? 4 : 0;
}

/**
 * Find a chance to contest a four-player hub again after paired approaches.
 *
 * @param e - Evaluation of the current position.
 * @param choices - Legal choices to search for the reply.
 * @returns Matching medium-ring choice, or undefined if unavailable.
 */
function pairedResponse(e: Evaluation, choices: Choice[]) {
    const { state: s, present, controller } = e.position;
    if (s.config.boardSize !== 4 || s.moveHistory.length < 12 || s.moveHistory.length >= 16 ||
        s.winners.length || s.defaulted.length || !(s.turnIndex & 1)) return;
    const me = e.seats[s.turnIndex].player;
    const start = START_STATIONS[4][s.turnIndex];
    const hub = start === 'NE' ? 'N' : 'S';
    const peer = s.turnIndex - 1;
    if (me.count || me.base !== start || controller[index[hub]] !== s.config.playerColors[peer]) return;
    for (const station of [start, START_STATIONS[4][peer]]) {
        const k = kind(station, hub, s.pathPattern[0]);
        if (!present[k] || !present[k ^ 1]) return;
    }
    return choices.find(({ move: m }) => m.station === hub &&
        m.pieceToAdd?.type === 'ring' && m.pieceToAdd.size === 'm');
}

/**
 * Rescore a shortlist, check immediate concessions and retain a fallback for widening.
 *
 * @param t - Root whose choices and checks are updated.
 * @param choices - Initial ordered root actions.
 * @param danger - Whether to screen for immediate loss or repetition.
 * @param options - Opening and void-avoidance settings.
 * @returns No value.
 */
function prepareRoot(t: Tree, choices: Choice[], danger: boolean, options: SearchOptions) {
    const { clock, state } = t.node;
    // The move can sit below the first 20. Evaluate it alongside the others,
    // retaining all other candidates for widening and the usual safety checks.
    const useStations = options.openingStations !== false && !clock.guide?.skipStationPrior;
    const paired = options.recontestPair && useStations
        ? pairedResponse(t.node.eval, choices) : undefined;
    if (paired) choices = [paired, ...choices.filter(c => c !== paired)];
    const checked = new Set<Choice>();
    const shortlist: Choice[] = [];
    const keepPlaying: Choice[] = [];
    let i = 0;
    let highest = -Infinity;
    const self = state.turnIndex;
    for (; i < choices.length && shortlist.length < 20; i++) {
        clock.check();
        const choice = choices[i];
        const child = t.node.play(choice);
        if (danger && concedes(state, child.state, () => child.eval, clock)) {
            if (child.state.endReason !== 'repetition') keepPlaying.push(choice);
            continue;
        }
        let priority: number;
        if (settled(child.state)) {
            // Score a shared draw on the same scale as the log odds below.
            priority = -2.45 * Math.log(Math.max(1, state.config.playerColors.length
                - state.winners.length - state.defaulted.length - 1));
        } else {
            const seats = child.eval.seats;
            const opponents = seats.filter((a, j) => j !== self && !a.player.finished);

            /**
             * Score one seat using the guide when available.
             *
             * @param a - Seat assessment from the child evaluation.
             * @returns Estimated race strength in this child position.
             */
            const strength = (a: typeof seats[number]) => {
                const base = raceStrength(child.eval, a);
                return clock.guide ? clock.guide.strength(child.eval, seats.indexOf(a), base) : base;
            };
            const values = opponents.map(strength);
            const peak = Math.max(...values);
            const threat = peak + 2.45 * Math.log(values.reduce((sum, v) => sum + Math.exp((v - peak) / 2.45), 0));
            priority = strength(seats[self]) - threat + 0.025 * Math.min(4, choice.priority);
            if (choice.policy !== undefined) priority += 0.2 * choice.policy;
            // A future seat can finish on this board. An intervening player might
            // disrupt them, so this warning changes a prior and never rejects a move.
            if (clock.guide?.threatCost && opponents.length >= 2 &&
                dangerAfter(child.eval, state.config.playerColors[self])) {
                priority -= clock.guide.threatCost;
            }
            priority -= retryCost(state, choice.move);
            if (clock.guide) priority -= clock.guide.retry(t.node.eval, child.eval, choice);
            if (state.config.boardSize === 4 && useStations) {
                if (paired) priority += choice === paired ? 6 : 0;
                else priority += stationPreference(t.node.eval, choice.move, options.contestedReply);
            } else if (options.secondSeatReply) {
                priority += secondSeatPreference(state, choice.move);
            }
        }
        if (priority > highest) {
            highest = priority;
            clock.select(choice.move);
        }
        const entry = { ...choice, priority };
        shortlist.push(entry);
        checked.add(entry);
    }
    shortlist.sort((a, b) => b.priority - a.priority);
    // If all actions concede the next place, a high-prior move can win the
    // visit count even with zero payoff. A void forfeits every remaining place.
    // Only let it compete here if there is no alternative that preserves play.
    if (!shortlist.length) {
        t.unavoidable = true;
        t.choices = options.avoidVoids !== false && keepPlaying.length ? keepPlaying : choices;
        t.checked = new Set(t.choices);
        clock.select(t.choices[0].move);
        return;
    }
    t.checked = checked;
    t.choices = shortlist.concat(choices.slice(i));
}

/**
 * Flag potential finishers beyond the next player without proving a forcing line.
 *
 * @param e - Evaluation of the current position.
 * @param self - Root player's zero-based seat index.
 * @returns Colors with a plausible finishing action before checking intervening moves.
 */
export function laterThreats(e: Evaluation, self: number) {
    const { state } = e.position;
    return e.seats.filter((a, i) => i !== self && i !== state.turnIndex && !a.player.finished &&
        canFinish(a) && possibleMoves({ ...state }, a.player.color).some(m => candidateWin(a, m)))
        .map(a => a.player.color);
}

/**
 * Run multiplayer tree search with progressive widening and optional defense checks.
 *
 * @param state - Playing three- or four-seat position.
 * @param options - Limits, rollout depth, seed, widening and safety settings.
 * @param guide - Optional evaluation and move-ordering guide.
 * @returns Recommended legal move, principal line, alternatives and work counters.
 * @throws If board size, seat count, search limits or the starting position are invalid.
 */
export function mcts(state: FinityGameState, options: MctsOptions = {}, guide?: SearchGuide): MctsResult {
    const n = state.config.playerColors.length;
    if ((n !== 3 && n !== 4) || state.config.boardSize !== n) throw new RangeError('MCTS requires a matching three- or four-player board');
    if (options.contestedReply !== undefined && !['outside', 'ring', 'cut'].includes(options.contestedReply)) {
        throw new Error('Invalid contestedReply');
    }
    const iterations = checkRange('iterations', options.iterations ?? Number.MAX_SAFE_INTEGER, 0, Number.MAX_SAFE_INTEGER);
    const plies = checkRange('rolloutPlies', options.rolloutPlies ?? 1, 0, 64);
    const rootWidening = checkRange('rootWidening', options.rootWidening ?? 1.35, 0, 100, false);
    const replyWidening = checkRange('replyWidening', options.replyWidening ?? 1.2, 0, 100, false);
    const exploration = checkRange('exploration', options.exploration ?? 1.05, 0, 100, false);
    const rng = seededRng(options.seed ?? 42);
    const actor = state.turnIndex;
    const hero = state.config.playerColors[actor];
    const clock = new Budget(state, 'mcts', options, guide);
    const { result } = clock;
    result.stats.rootMovesVisited = 0;
    result.stats.rootMovesRevisited = 0;

    /**
     * Stop the rollout after the root player finishes or the game settles.
     *
     * @param s - Current simulated position.
     * @returns True when no further simulated action is needed.
     */
    const done = (s: FinityGameState) => settled(s) || s.winners.includes(hero);
    let root: Tree | undefined;
    const remaining = n - state.winners.length - state.defaulted.length;
    const verify = options.verifyDefense && !options.coverThreats && remaining >= 3;

    /**
     * Look for a later-seat threat after an explored move.
     *
     * @param edge - Root edge leading to the position to check.
     * @returns Threatening color if detected, otherwise undefined.
     */
    function warned(edge: Edge) {
        const child = edge.child.node;
        if (settled(child.state) || child.state.winners.length !== state.winners.length) return;
        return dangerAfter(child.eval, hero);
    }
    try {
        const initial = clock.prepare(1);
        if (!initial) return clock.finish();
        root = leaf(new Node(state, clock, initial.e));
        root.choices = initial.choices;
        const danger = initial.e.seats.some((a, i) => i !== actor && !a.player.finished && a.player.count >= 6);
        const checkReplies = danger || repetitionRisk(state);
        prepareRoot(root, initial.choices, checkReplies, options);
        // Leave time for the proof only if the leading move has a real warning.
        // No time is reserved for fixed-work runs without a deadline.
        const reserve = verify && danger && !root.unavoidable && Number.isFinite(clock.deadline)
            ? clock.deadline - Math.min(250, (clock.deadline - clock.start) * 0.24) : Infinity;
        for (let i = 0; i < iterations; i++) {
            clock.check();
            if (reserve !== Infinity && i > 0 && i % 8 === 0 && performance.now() >= reserve) {
                const top = ranked(root);
                if (top.length > 1 && warned(top[0])) {
                    result.stats.stop = 'time';
                    break;
                }
            }
            let current: Tree = root;
            const path: Tree[] = [current];
            while (!done(current.node.state)) {
                clock.check();
                const choices = actions(current);
                // A positive coefficient opens more choices as visits accumulate.
                // Zero keeps the fixed minimum at that level.
                const limit = current === root ? 3 + Math.floor(rootWidening * Math.sqrt(current.visits))
                    : 1 + Math.floor(replyWidening * current.visits ** 0.44);
                let fresh: Edge | undefined;
                while (current.edges.length < limit && current.cursor < choices.length) {
                    clock.check();
                    const c = choices[current.cursor++];
                    const next = current.node.play(c);
                    if (current === root && !current.checked?.has(c) && checkReplies &&
                        concedes(state, next.state, () => next.eval, clock)) continue;
                    const prior = current === root
                        ? current.checked?.has(c) ? 0.03 + Math.exp((c.priority - choices[0].priority) / 0.65) : 0.025
                        : 0.07 + Math.exp(Math.min(0, (c.priority - choices[0].priority) / 0.9));
                    fresh = { choice: c, child: leaf(next), prior };
                    current.edges.push(fresh);
                    result.stats.nodes++;
                    if (current === root && current.edges.length === 1) clock.select(c.move);
                    break;
                }
                if (!current.edges.length) break;
                const edge: Edge = fresh ?? select(current, exploration, current.node.state.winners.length > state.winners.length);
                path.push(edge.child);
                current = edge.child;
                if (fresh) break;
            }
            if (path.length === 1) {
                result.stats.stop = 'forced';
                return clock.finish();
            }
            if (options.scoreReplies && path.length === 2 && !current.visits && !done(current.node.state)) {
                scoreReplies(current);
            }
            const payoff = simulate(current, plies, rng, done);
            for (const t of path) {
                t.visits++;
                for (let j = 0; j < n; j++) t.totals[j] += payoff[j];
            }
            result.stats.iterations++;
            result.stats.depth = Math.max(result.stats.depth, path.length - 1);
        }
        if (result.stats.stop !== 'time') result.stats.stop = 'iterations';
    } catch (error) {
        if (error !== STOP) throw error;
    }

    /**
     * Rank explored actions by visits and then by total payoff to the actor.
     *
     * @param t - Decision node whose actor breaks ties.
     * @returns A sorted list of visited edges.
     */
    function ranked(t: Tree) {
        const i = t.node.state.turnIndex;
        return t.edges.filter(x => x.child.visits > 0)
            .sort((x, y) => y.child.visits - x.child.visits || y.child.totals[i] - x.child.totals[i]);
    }
    if (root?.visits) {
        const leaders = ranked(root);
        result.stats.rootMovesVisited = leaders.length;
        result.stats.rootMovesRevisited = leaders.filter(edge => edge.child.visits > 1).length;
        if (verify && !root.unavoidable && leaders.length > 1) {
            try {
                clock.check();
                const later = warned(leaders[0]);
                const proof = later && allRepliesLose(leaders[0].child.node.eval, later, clock.check);
                if (later && proof) {
                    const candidates = leaders.slice(1, 8).map((edge, j) => ({ edge, i: j + 1 }));
                    // For Hard try defenses that already remove the warning before ones that
                    // depend on a very specific rescue by the intervening player.
                    if (guide?.threatCost) {
                        const risks = candidates.map(({ edge }) => {
                            clock.check();
                            return Number(!!warned(edge));
                        });
                        candidates.sort((a, b) => risks[a.i - 1] - risks[b.i - 1]);
                    }
                    for (const { i } of candidates) {
                        clock.check();
                        const child = leaders[i].child.node;
                        if (settled(child.state) || child.state.winners.length !== state.winners.length) continue;
                        const witness = defenseWitness(child.eval, clock.check);
                        if (!witness) continue;
                        result.cover = {
                            original: leaders[0].choice.move, threats: [later], rank: i + 1,
                            verified: { ...proof, witness }
                        };
                        leaders.unshift(...leaders.splice(i, 1));
                        break;
                    }
                }
            } catch (error) {
                // Never apply a partial verification. Preserve the tree result on timeout.
                if (error !== STOP) throw error;
            }
        }
        if (options.coverThreats && !root.unavoidable && remaining >= 3 && leaders.length > 1) {

            /**
             * List possible later-seat finishers after a proposed root action.
             *
             * @param edge - Explored candidate edge.
             * @returns Threatening colors or an empty array for a settled position.
             */
            const exposed = (edge: Edge) => settled(edge.child.node.state)
                ? [] : laterThreats(edge.child.node.eval, actor);

            const threats = exposed(leaders[0]);
            if (threats.length) {
                const i = leaders.findIndex((edge, j) => j > 0 && !exposed(edge).length);
                if (i > 0) {
                    result.cover = { original: leaders[0].choice.move, threats, rank: i + 1 };
                    leaders.unshift(...leaders.splice(i, 1));
                }
            }
        }
        result.alternatives = leaders.slice(0, 8).map(({ choice, child }) => ({
            move: choice.move, score: child.totals[actor] / child.visits, visits: child.visits,
        }));
        const best = result.alternatives[0];
        if (best) {
            clock.select(best.move, best.score);
            let t = leaders[0].child;
            while (t.edges.length) {
                const top = ranked(t)[0];
                if (!top) break;
                result.line.push(top.choice.move);
                t = top.child;
            }
        }
    }
    return clock.finish();
}
