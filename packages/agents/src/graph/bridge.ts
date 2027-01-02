/**
 * @file Suggest a return arrow or base transfer between neighboring inner stations for selected
 * four-player turns.
 */

import { applyMove, type MoveAction, type StationName } from '@finity/engine';
import type { Evaluation } from '../search/evaluate';
import { canFinish, type Choice } from '../search/policy';
import { describe, type Holdings } from '../search/position';
import { kind, popcount, station } from '../search/routes';
const INNER = 0b1111110; // N, NE, SE, S, SW, NW occupy bits 1 through 6.

/**
 * Test neighboring inner station bits, including the wraparound pair.
 *
 * @param bits - Station bit mask.
 * @returns True for a mask containing any adjacent inner stations.
 */
function adjacent(bits: number) {
    const inner = bits & INNER;
    return !!(inner & (inner << 1)) || (inner & 0b1000010) === 0b1000010;
}

/**
 * Count rings at the six inner stations across all three sizes.
 *
 * @param seat - Player holdings to inspect.
 * @returns Total number of inner rings.
 */
function innerCount(seat: Holdings) {
    return popcount(seat.r1 & INNER) + popcount(seat.r2 & INNER) + popcount(seat.r3 & INNER);
}
type Step = 'reach' | 'seize' | 'recover' | 'dislodge' | 'lock';
interface Bridge {
    move: MoveAction;
    idea: Step;
    home: StationName;
    target: StationName;
    score: number;
}
/**
 * Try legal actions around a contested inner station and reject suggestions that lose local support.
 *
 * @param e - Evaluation of the current position.
 * @param choices - Legal root choices to consider.
 * @returns Best surviving proposal with its tactical purpose, or undefined.
 */
export function returningBridge(e: Evaluation, choices: Choice[]): Bridge | undefined {
    const { state: s, controller, present } = e.position;
    const p = s.turnIndex, round = 1 + Math.floor(s.moveHistory.length / 4);
    if (s.config.boardSize !== 4 || (p !== 1 && p !== 3) || round < 7 || round > 28 ||
        s.winners.length || s.defaulted.length || e.seats.some(canFinish)) return;
    const me = e.seats[p].player;
    if (adjacent(me.control & me.r1)) return;
    const first = s.pathPattern[0], board = s.board.stations;

    /**
     * Find the first occupied ring opening.
     *
     * @param i - Inner station number.
     * @returns Owner of that ring, or undefined for an empty stack.
     */
    const lowest = (i: number) => board[station(i)].rings.find(Boolean)?.color;

    /**
     * Look up a legal action adding a first-pattern-color arrow.
     *
     * @param from - Arrow origin.
     * @param to - Arrow destination.
     * @returns First matching move, or undefined.
     */
    const arrow = (from: StationName, to: StationName) => choices.find(({ move }) => {
        const a = move.pieceToAdd;
        return a?.type === 'arrow' && a.color === first && a.fromStation === from && a.toStation === to;
    })?.move;
    let best: Bridge | undefined;
    for (let t = 1; t <= 6; t++) {
        const target = station(t), post = board[target].basePost;
        // An enemy post prevents a transfer. Our own post means we already landed.
        if ((post && post !== me.color) || !lowest(t) || lowest(t) === me.color) continue;
        const landed = post === me.color;
        if (!landed && (round > 25 || adjacent(me.control))) continue;
        const occupied = board[target].rings.filter(r => r && r.color !== me.color).length;
        for (const h of [t === 1 ? 6 : t - 1, t === 6 ? 1 : t + 1]) {
            if (controller[h] !== me.color || lowest(h) !== me.color) continue;
            const home = station(h);
            const back = present[kind(target, home, first)], out = present[kind(home, target, first)];

            /**
             * Simulate a possible transfer and retain it if it improves the current suggestion.
             *
             * @param move - Proposed legal action, if available.
             * @param idea - Tactical step being considered.
             * @param priority - Initial score before ring gains and losses.
             * @returns No value.
             */
            const offer = (move: MoveAction | undefined, idea: Step, priority: number) => {
                if (!move) return;
                const after = describe(applyMove(s, move)), self = after.players[p];
                if (self.count < me.count - 2 || innerCount(self) < innerCount(me) ||
                    !(self.control & self.r1 & (1 << h))) return;
                if (idea === 'seize' && !adjacent(self.control)) return;
                if (idea === 'dislodge') {
                    const damage = e.seats.reduce((n, a, i) =>
                        n + (i === p ? 0 : a.player.rings[t] - after.players[i].rings[t]), 0);
                    if (damage <= 0) return;
                    priority += damage;
                }
                const score = priority + .25 * occupied + .5 * (self.count - me.count);
                if (!best || score > best.score) best = { move, idea, home, target, score };
            };
            if (landed) {
                if (!back) offer(arrow(target, home), 'recover', 12);
                for (const { move } of choices) {
                    const a = move.pieceToRemove;
                    if (move.type === 'remove' && a?.type === 'arrow' && a.toStation === target) {
                        offer(move, 'dislodge', 15);
                    }
                }
                if (back && !out) offer(arrow(home, target), 'lock', 10);
            } else if (back) {
                offer(choices.find(({ move: m }) => m.pieceToAdd?.type === 'basePost' &&
                    m.pieceToAdd.toStation === target)?.move, 'seize', 7 + out);
            } else {
                const move = arrow(target, home);
                if (!move) continue;
                // Stop proposing this approach after two tries in six personal turns.
                let attempts = 0;
                for (let i = s.moveHistory.length - 4; i >= 0 && i >= s.moveHistory.length - 24; i -= 4) {
                    const a = s.moveHistory[i].move.pieceToAdd;
                    if (a?.type === 'arrow' && a.color === first && a.fromStation === target && a.toStation === home) attempts++;
                }
                if (attempts < 2) offer(move, 'reach', out && move.type === 'place' ? 3 : 2);
            }
        }
    }
    return best;
}
