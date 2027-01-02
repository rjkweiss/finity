/**
 * @file Check whether an intervening player can prevent a later opponent's finish before overriding
 * a multiplayer recommendation.
 */
import {
    applyMove, currentPlayer, legalMoves, possibleMoves, type MoveAction, type PlayerColor,
} from '@finity/engine';
import { evaluatePosition, type Evaluation } from './evaluate';
import { candidateWin, canFinish, findWin, order, winsNext } from './policy';

/**
 * Screen the first continuing seat after the current actor for a possible finish.
 *
 * @param e - Evaluation after the proposed root move.
 * @param hero - Root player's color.
 * @returns Potentially winning opponent, or undefined when no candidate is detected.
 */
export function dangerAfter(e: Evaluation, hero: PlayerColor): PlayerColor | undefined {
    const { state: s } = e.position;
    if (s.playStatus !== 'playing' || s.winners.includes(hero)) return;
    const colors = s.config.playerColors;
    for (let j = 1; j < colors.length; j++) {
        const k = (s.turnIndex + j) % colors.length;
        const a = e.seats[k];
        if (a.player.finished) continue;
        const later = colors[k];
        if (later === hero || !canFinish(a)) return;
        return possibleMoves({ ...s }, later).some(m => candidateWin(a, m)) ? later : undefined;
    }
}

/**
 * Check whether every legal reply allows the specified player to finish next.
 *
 * @param e - Evaluation of the position facing the intervening seat.
 * @param later - Threatening player following the intervening seat.
 * @param check - Budget check that can interrupt the search.
 * @returns Counts of replies and direct awards, or undefined without proof.
 */
export function allRepliesLose(e: Evaluation, later: PlayerColor, check: () => void) {
    const { state: s } = e.position;
    const replies = legalMoves({ ...s });
    const rank = s.winners.length;
    let awards = 0;
    if (!replies.length) return;
    for (const { move } of order(e, replies)) {
        check();
        const t = applyMove(s, move);
        if (t.endReason === 'repetition') return;
        if (t.winners[rank]) {
            if (t.winners[rank] !== later) return;
            awards++;
        } else if (t.playStatus !== 'playing' || currentPlayer(t) !== later
            || !findWin(evaluatePosition(t), undefined, check)) return;
    }
    return { replies: replies.length, awards };
}

/**
* Seek a non-void reply denying the next seat a finish and rule out immediate wins by the intervening
 * player.
 *
 * @param e - Evaluation after the replacement action.
 * @param check - Budget check that can interrupt the search.
 * @returns A defensive reply if verified, otherwise undefined.
 */
export function defenseWitness(e: Evaluation, check: () => void): MoveAction | undefined {
    const { state: s } = e.position;
    if (s.playStatus !== 'playing') return;
    const replies = legalMoves({ ...s });
    let reply: MoveAction | undefined;
    for (const { move } of order(e, replies)) {
        check();
        const t = applyMove(s, move);
        if (t.endReason === 'repetition') continue;
        if (winsNext(s, t)) return;
        if (reply || t.winners.length !== s.winners.length) continue;
        if (t.playStatus !== 'playing') {
            reply = move;
            continue;
        }
        if (findWin(evaluatePosition(t), undefined, check)) continue;
        const wins = legalMoves(t).some(action => {
            check();
            return winsNext(t, applyMove(t, action));
        });
        if (!wins) reply = move;
    }
    return reply;
}
