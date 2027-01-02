/**
 * @file Search two-player positions by iterative deepening, alpha–beta pruning and selective
 * tactical extensions.
 */

import { SearchAgent, type AgentOptions } from './search/agent';
import { legalMoves, STATION_SLOTS, type FinityGameState, type MoveAction } from '@finity/engine';
import {
    Budget, checkRange, concedes, Node, repetitionRisk, settled, STOP, type SearchGuide, type SearchOptions, type SearchResult,
} from './search/common';
import { advantage } from './search/evaluate';
import { canFinish, findWin, order, type Choice } from './search/policy';
import { proveBaseSetup } from './search/setups';

export type MinimaxOptions = Pick<SearchOptions,
    'timeMs' | 'signal' | 'weights' | 'width' | 'rootWidth' | 'maxDepth' | 'maxNodes' |
    'pvs' | 'reductions' | 'openingReply' | 'basePressure' | 'baseSetups' | 'extensions'>;

export class MinimaxAgent extends SearchAgent {
    readonly description = 'Two-player minimax with iterative deepening and verified tactical finishes.';

    /**
     * Configure a reusable duel player.
     *
     * @param options - Minimax limits, search options and display overrides.
     */
    constructor(private readonly options: AgentOptions<MinimaxOptions> = {}) {
        super(options.id ?? 'ai-minimax', options.label ?? 'Minimax');
    }

    /**
     * Run the configured duel search for one turn.
     *
     * @param state - Current game position.
     * @param signal - Optional signal for cancelling this search or operation.
     * @returns Minimax result containing the selected action.
     */
    protected search(state: FinityGameState, signal: AbortSignal) {
        return minimax(state, { ...this.options, signal });
    }
}

const MATE = 10_000;
interface Branch {
    choices?: Choice[];
    reserve?: Choice[];
    win?: MoveAction | null;
    best?: Choice;
    forcedReplies?: number;
}

/**
 * Look up a legal book reply to an opening arrow from N.
 *
 * @param s - Position immediately after the first move.
 * @param choices - Ordered legal replies.
 * @returns Matching contest from S, or undefined outside the two book cases.
 */
function contestedOpening(s: FinityGameState, choices: Choice[]) {
    if (s.config.boardSize !== 2 || s.turnIndex !== 1 || s.moveHistory.length !== 1) return;
    const first = s.moveHistory[0].move;
    const a = first.pieceToAdd;
    if (first.type !== 'place' || a?.type !== 'arrow' || a.color !== s.pathPattern[0] || a.fromStation !== 'N') return;
    if (a.toStation !== 'NE' && a.toStation !== 'NW') return;
    const target = a.toStation === 'NE' ? 'SE' : 'SW';
    const slot = STATION_SLOTS.S[target]![target === 'SE' ? 'L' : 'R'];
    return choices.find(({ move }) => {
        const add = move.pieceToAdd;
        return add?.type === 'arrow' && add.fromStation === 'S' && add.toStation === target &&
            add.color === a.color && add.slotId === slot;
    });
}

/**
 * Search from the active player's perspective and retain a legal fallback on budget exhaustion.
 *
 * @param state - Playing two-seat position.
 * @param options - Depth, width, work, time and tactical settings.
 * @param guide - Optional move-ordering, value and loss-rescue guidance.
 * @returns Recommended move, estimated score, line, alternatives and search statistics.
 * @throws If the board is not a duel or the position or limits are invalid.
 */
export function minimax(state: FinityGameState, options: MinimaxOptions = {}, guide?: SearchGuide): SearchResult {
    if (state.config.playerColors.length !== 2 || state.config.boardSize !== 2) {
        throw new RangeError('Minimax requires two seats on the two-player board');
    }
    const width = checkRange('width', options.width ?? 7, 0, 1000);
    const rootWidth = checkRange('rootWidth', options.rootWidth ?? (width ? 16 : 0), 0, 1000);
    const depthLimit = checkRange('maxDepth', options.maxDepth ?? 12, 1, 64);
    const extensions = checkRange('extensions', options.extensions ?? 1, 0, 8);
    const clock = new Budget(state, 'minimax', options, guide);
    const { result } = clock;
    if (options.pvs) result.stats.pvs = { probes: 0, fullSearches: 0 };
    const pvs = result.stats.pvs;
    if (options.reductions) result.stats.reductions = { probes: 0, fullSearches: 0 };
    const reductions = result.stats.reductions;
    const seat = state.turnIndex;
    const hero = state.config.playerColors[seat];
    const rival = state.config.playerColors[1 - seat];
    const rescueLoss = guide?.rescueLoss;
    const branches = new WeakMap<Node, Branch>();
    let rescue: { move: MoveAction; score: number; proof: NonNullable<SearchResult['rescue']> } | undefined;

    /**
     * Blend the root seat's handcrafted evaluation with any supplied guide.
     *
     * @param e - Evaluation at the search frontier.
     * @returns Estimated advantage from the root player's perspective.
     */
    function estimate(e: ReturnType<typeof clock.evaluate>) {
        const base = advantage(e, seat);
        return guide ? guide.advantage(e, seat, base) : base;
    }

    /**
     * Score a completed duel, preferring earlier wins and discouraging repetition by its initiator.
     *
     * @param s - Settled position.
     * @param ply - Half-moves from the root.
     * @returns Depth-adjusted win or loss value, repetition penalty or zero for a draw.
     */
    function terminal(s: FinityGameState, ply: number): number {
        if (s.winners.length) return s.winners[0] === hero ? MATE - ply : ply - MATE;
        if (s.endReason === 'repetition') {
            // Voiding the game loses for everyone. Discourage the player causing it
            // at either side of the zero-sum tree, without calling it a win.
            return s.moveHistory.at(-1)?.color === hero ? -500 : 500;
        }
        return 0;
    }

    /**
     * Try a narrow principal-variation window and widen it if the score could improve.
     *
     * @param child - Child search node.
     * @param depth - Remaining search depth in half-moves.
     * @param alpha - Lower score bound.
     * @param beta - Upper score bound.
     * @param ply - Distance from the root in half-moves.
     * @param extra - Remaining tactical extensions.
     * @param maximize - Whether the parent seeks the highest score.
     * @returns Child score or a bound sufficient for a cutoff.
     */
    function probe(child: Node, depth: number, alpha: number, beta: number,
        ply: number, extra: number, maximize: boolean) {
        const lo = maximize ? alpha : beta - 1e-6;
        const hi = maximize ? alpha + 1e-6 : beta;
        if (pvs && lo < hi && alpha <= lo && hi <= beta && (alpha < lo || hi < beta)) {
            pvs.probes++;
            const bound = search(child, depth, lo, hi, ply, extra);
            if (bound <= alpha || bound >= beta) return bound;
            pvs.fullSearches++;
        }
        return search(child, depth, alpha, beta, ply, extra);
    }

    /**
     * Evaluate a branch with alpha–beta pruning, tactical extensions and optional depth reductions.
     *
     * @param node - Position and lazy child cache.
     * @param depth - Remaining ordinary search depth.
     * @param alpha - Lower score bound.
     * @param beta - Upper score bound.
     * @param ply - Half-moves from the root.
     * @param extra - Remaining extension budget.
     * @returns Score or cutoff bound from the root player's perspective.
     */
    function search(node: Node, depth: number, alpha: number, beta: number, ply: number, extra: number): number {
        clock.count();
        const s = node.state;
        if (settled(s)) return terminal(s, ply);
        const e = node.eval;
        const active = e.seats[s.turnIndex];
        const enemy = e.seats[1 - s.turnIndex];
        const maximize = s.turnIndex === seat;
        const leaf = depth <= 0;
        if (leaf && !extensions) return estimate(e);
        let info = branches.get(node);
        if (!info) {
            info = {};
            branches.set(node, info);
        }
        if (info.win === undefined && canFinish(active)) {
            info.win = findWin(e, undefined, clock.check) ?? null;
        }
        if (info.win) return maximize ? MATE - ply - 1 : ply + 1 - MATE;
        if (leaf && !extra) return estimate(e);
        const threat = canFinish(enemy);
        const quiet = leaf && !threat;
        let best = quiet ? estimate(e) : maximize ? -Infinity : Infinity;
        if (quiet) {
            if (!enemy.worstCut || (maximize ? best >= beta : best <= alpha)) return best;
            if (maximize) alpha = Math.max(alpha, best);
            else beta = Math.min(beta, best);
        }
        if (!info.choices) {
            const choices = order(e);
            const sorted = guide?.order(e, choices, ply) ?? choices;
            // A selective interior node still considers a direct cut even when every
            // ordinary beam slot went to progress moves.
            const keep = width && sorted.length > width ? sorted.slice(0, width) : sorted;
            if (keep !== sorted && enemy.worstCut) {
                const cut = sorted.find(c => c.cut >= enemy.worstCut);
                if (cut && !keep.includes(cut)) keep.push(cut);
            }
            if (keep !== sorted && threat) info.reserve = sorted.slice(width).filter(c => !keep.includes(c));
            info.choices = keep;
        }
        const choices = info.choices;
        let nextBest: Choice | undefined;
        // In the second iteration a forcing attack can trigger a full defensive
        // extension. Count actual wins from the engine, never a large heuristic.
        const verify = rescueLoss && ply === 2 && leaf && threat;
        let losses = 0;
        // If every shortlisted defense loses on the next move, widen until
        // a single counterexample is found or all legal replies are exhausted.
        // A far-away blocker, for example, can close the last channel to C.
        for (let i = 0; i < choices.length || info.reserve?.length; i++) {
            if (i === choices.length) {
                const loss = (maximize ? -1 : 1) * best;
                if (loss < MATE - ply - 2) break;
                choices.push(info.reserve!.shift()!);
            }
            const c = choices[i];
            if (quiet && !c.cut) continue;
            const child = node.play(c);
            if (quiet && !settled(child.state) &&
                child.eval.seats[1 - s.turnIndex].player.count >= enemy.player.count) continue;
            // Only for later responses at an interior node, never at the root or in a
            // tactical extension. A reduced search cannot raise the incumbent by itself.
            if (reductions && depth >= 3 && i >= 3 && !c.finish && !c.cut && !threat &&
                Number.isFinite(best) && Math.abs(best) < MATE / 2) {
                reductions.probes++;
                const reduced = probe(child, depth - 2, alpha, beta, ply + 1, extra, maximize);
                if (maximize ? reduced <= best : reduced >= best) continue;
                reductions.fullSearches++;
            }
            const score = pvs && i > 0 && depth > 1
                ? probe(child, depth - 1, alpha, beta, ply + 1, extra, maximize)
                : search(child, depth - 1, alpha, beta, ply + 1, leaf ? extra - 1 : extra);
            if (verify) {
                const lost = child.state.endReason !== 'repetition' && child.state.winners[0] === rival;
                if (lost || branches.get(child)?.win) losses++;
            }
            if (maximize ? score > best : score < best) {
                best = score;
                nextBest = c;
            }
            if (maximize) alpha = Math.max(alpha, best);
            else beta = Math.min(beta, best);
            if (beta <= alpha) {
                result.stats.cutoffs++;
                break;
            }
        }
        if (!Number.isFinite(best)) return estimate(e);
        // At a threatened node the full legal list is split between choices
        // and reserve. A skipped reply or a cutoff cannot certify the attack.
        if (verify && !info.reserve?.length && losses > 0 && losses === choices.length &&
            losses === legalMoves(s).length) info.forcedReplies = losses;
        if (nextBest) {
            info.best = nextBest;
            const i = choices.indexOf(nextBest);
            if (i > 0) choices.unshift(...choices.splice(i, 1));
        }
        return best;
    }

    try {
        const initial = clock.prepare(MATE - 1);
        if (!initial) return clock.finish();
        const root = new Node(state, clock, initial.e);
        const opposing = initial.e.seats[1 - seat];
        let moves = initial.choices;
        if (options.openingReply !== false && rootWidth && width && initial.e.position.arrowCount === 1 &&
            !initial.e.seats.some(a => a.player.count) && !repetitionRisk(state)) {
            const reply = contestedOpening(state, moves);
            if (reply) {
                clock.select(reply.move);
                result.stats.stop = 'opening';
                return clock.finish();
            }
        }
        if (rootWidth) {
            if (opposing.player.count >= 6 || repetitionRisk(state)) {
                const safe: Choice[] = [];
                for (const c of moves) {
                    clock.check();
                    const after = root.play(c);
                    if (!concedes(state, after.state, () => after.eval, clock)) {
                        if (!safe.length) clock.select(c.move);
                        safe.push(c);
                        if (safe.length >= rootWidth) break;
                    }
                }
                if (safe.length) moves = safe;
            }
            moves = moves.slice(0, rootWidth);
        }
        // The main planner works from the current base. A reversal that hurts
        // those plans can still win from a different start on our next turn.
        if (options.baseSetups !== false && rootWidth && width && extensions && depthLimit >= 3 && clock.maxNodes > 0) {
            const proof = proveBaseSetup(initial.e, initial.choices.slice(rootWidth), clock.moves, clock.check);
            if (proof) {
                const score = MATE - 3;
                clock.select(proof.line[0], score);
                result.proof = proof;
                result.line = proof.line;
                result.stats.depth = 3;
                result.stats.stop = 'proven';
                result.alternatives = [{ move: result.move, score, bound: 'exact' }];
                return clock.finish();
            }
        }
        const policyOrder = rescueLoss ? moves.slice() : undefined;
        for (let depth = 1; depth <= depthLimit; depth++) {
            let best = -Infinity;
            let picked = moves[0];
            const scores = new Map<Choice, number>();
            let refuted: SearchResult['rescue'];
            for (let i = 0; i < moves.length; i++) {
                const c = moves[i];
                clock.check();
                const score = pvs && depth > 1 && best > -Infinity
                    ? probe(root.play(c), depth - 1, best, Infinity, 1, extensions, true)
                    : search(root.play(c), depth - 1, best, Infinity, 1, extensions);
                scores.set(c, score);
                if (policyOrder && depth === 2 && i === 0 && c.move === result.move && score <= -MATE + 4) {
                    const attacker = root.play(c);
                    const attack = branches.get(attacker)?.best;
                    const replies = attack && branches.get(attacker.play(attack))?.forcedReplies;
                    if (attack && replies) {
                        refuted = { original: c.move, attack: attack.move, replies };
                        // The one-ply value just failed. Reconsider the remaining moves
                        // in the policy's original order, which may rank a defense higher.
                        moves = [c, ...policyOrder.filter(x => x !== c)];
                    }
                }
                if (score > best) {
                    picked = c;
                    best = score;
                    if (depth === 1) clock.select(c.move, score);
                    // Only save a replacement which finished its own search and
                    // outscored a verified loss. A partial probe is never enough.
                    if (refuted && score > -MATE + 4) rescue = { move: c.move, score, proof: refuted };
                }
            }
            // On completion the ordinary principal variation supersedes any rescue.
            rescue = undefined;
            clock.select(picked.move, best);
            result.stats.depth = depth;
            result.stats.iterations++;
            result.stats.stop = 'depth';
            moves.sort((a, b) => scores.get(b)! - scores.get(a)!);
            result.alternatives = moves.slice(0, 8).map(c => ({
                move: c.move, score: scores.get(c)!, bound: c === picked ? 'exact' : 'upper',
            }));
            let branch = root.play(picked);
            for (let i = 1; i < depth + extensions; i++) {
                const next = branches.get(branch);
                if (next?.win) {
                    result.line.push(next.win);
                    break;
                }
                if (!next?.best) break;
                result.line.push(next.best.move);
                branch = branch.play(next.best);
            }
            if (best >= MATE - depth - extensions) break;
        }
    } catch (error) {
        if (error !== STOP) throw error;
        if (rescue) {
            clock.select(rescue.move, rescue.score);
            result.rescue = rescue.proof;
            result.alternatives = []; // The last complete shortlist is stale.
        }
    }
    return clock.finish();
}
