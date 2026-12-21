/**
 * Narrow multiplayer defense. A warning alone never vetoes a move.
 * The suggested line must give the same later opponent a finish after
 * every legal intervening action. A repetition or draw defeats this test.
 */
import {
    applyMove, currentPlayer, legalMoves, possibleMoves, type FinityGameState, type MoveAction, type PlayerColor,
} from '@finity/engine';
import { evaluatePosition, type Evaluation } from './evaluate';
import { candidateWin, canFinish, findWin, order, winsNext } from './policy';

/** The second opponent who will actually play. Skip retired seats. */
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
 * Check the original choice. One verified winning move per reply is
 * enough. Missing a finish in the quick filter merely keeps the tree's
 * recommendation. A void, draw, or different finisher also keeps it.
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
 * For a replacement, require a witness. The intervening seat cannot
 * finish immediately. It must be able to leave a draw or a board with
 * no winning move for the following seat. Verify that absence directly.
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
