import {
    applyMove, currentPlayer, legalMoves, type FinityGameState, type MoveAction,
} from '@finity/engine';

export interface FinishCheck {
    /** Forced means the win is certain by the end of the mover's following turn. */
    status: 'immediate' | 'forced' | 'refuted' | 'ends-without-win';
    /** Total legal replies, and the number needed to establish the result. */
    legalReplies: number;
    repliesChecked: number;
    finishingMovesChecked: number;
    /** A refutation if available, or one example line if every reply loses. */
    line: MoveAction[];
    /** Legal move indices for following the exact same line in a replay. */
    indices: number[];
}

const same = (a: MoveAction, b: MoveAction) => JSON.stringify(a) === JSON.stringify(b);

/**
 * Exact, bounded two-player test. The only source of actions and outcomes is
 * the rules engine. A single defending reply refutes the claim, but the
 * attacker may use a different finishing move against each legal reply.
 */
export function checkForcedFinish(state: FinityGameState, legalIndex: number, check?: () => void): FinishCheck {
    check?.();
    if (state.config.playerColors.length !== 2 || state.playStatus !== 'playing' ||
        state.winners.length || state.defaulted.length || !currentPlayer(state)) {
        throw new Error('Expected a live two-player decision');
    }
    const hero = currentPlayer(state);
    const move = legalMoves(state)[legalIndex];
    if (!Number.isInteger(legalIndex) || !move) throw new RangeError('Invalid legal move index');
    const wins = (s: FinityGameState) => s.winners[0] === hero && s.endReason !== 'repetition';
    const after = applyMove(state, move);
    const result: FinishCheck = {
        status: 'ends-without-win', legalReplies: 0, repliesChecked: 0, finishingMovesChecked: 0,
        line: [move], indices: [legalIndex],
    };
    if (after.playStatus === 'over') {
        if (wins(after)) result.status = 'immediate';
        return result;
    }
    const replies = legalMoves(after);
    if (!replies.length) throw new Error('Engine returned no legal reply');
    result.legalReplies = replies.length;
    let hint: MoveAction | undefined;
    for (const [r, reply] of replies.entries()) {
        check?.();
        result.repliesChecked++;
        const child = applyMove(after, reply);
        if (wins(child)) {
            if (r === 0) { result.line.push(reply); result.indices.push(r); }
            continue;
        }
        // A previously successful response is a useful first try. It is always
        // rechecked for legality and for the actual result on this board.
        const moves = child.playStatus === 'playing' ? legalMoves(child) : [];
        const preferred = hint ? moves.findIndex(m => same(m, hint!)) : -1;
        const finish = (i: number) => {
            if ((result.finishingMovesChecked & 15) === 0) check?.();
            result.finishingMovesChecked++;
            return wins(applyMove(child, moves[i]));
        };
        const index = preferred >= 0 && finish(preferred) ? preferred :
            moves.findIndex((_, i) => i !== preferred && finish(i));
        if (index < 0) {
            result.status = 'refuted';
            result.line = [move, reply];
            result.indices = [legalIndex, r];
            return result;
        }
        hint = moves[index];
        if (r === 0) {
            result.line.push(reply, hint);
            result.indices.push(r, index);
        }
    }
    result.status = 'forced';
    return result;
}
