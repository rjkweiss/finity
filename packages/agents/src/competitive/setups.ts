/**
 * @file Find quiet duel preparations that would enable a verified win from a relocated base.
 */

import type { MoveAction } from '@finity/engine';
import type { Evaluation } from './evaluate';
import type { Choice } from './policy';
import { checkForcedFinish } from './proof';
import { index, kind, popcount, routesFrom } from './routes';

/**
 * Check off-list moves that supply the sole missing ring or crossing for a new base.
 *
 * @param e - Evaluation of the current position.
 * @param reserve - Legal choices outside the primary shortlist.
 * @param moves - Full engine list with the same move objects, in original order.
 * @param check - Budget check that can interrupt the search.
 * @returns First proven next-turn finish, or undefined if none is established.
 */
export function proveBaseSetup(
    e: Evaluation,
    reserve: Choice[],
    moves: MoveAction[],
    check?: () => void,
) {
    const { state, arrows: [a0, a1, a2] } = e.position;
    const p = e.seats[state.turnIndex].player;
    if (p.count < 6 || !reserve.length) return;
    let rings = 0;
    const arrows = new Uint8Array(96);
    for (const st of Object.values(state.board.stations)) {
        if (st.id === 'C' || st.basePost) continue;
        check?.();
        const { masks } = routesFrom(state, st.id);
        for (let i = 0; i < masks.length; i += 6) {
            const r1 = masks[i] & ~p.r1, r2 = masks[i + 1] & ~p.r2, r3 = masks[i + 2] & ~p.r3;
            const deficit = popcount(r1) + popcount(r2) + popcount(r3);
            if (deficit > 1) continue;
            const lo = masks[i + 3] & ~a0, mid = masks[i + 4] & ~a1, hi = masks[i + 5] & ~a2;
            if (deficit + popcount(lo) + popcount(mid) + popcount(hi) !== 1) continue;
            if (deficit) rings |= r1 | r2 | r3;
            else arrows[lo ? 31 - Math.clz32(lo) : mid ? 63 - Math.clz32(mid) : 95 - Math.clz32(hi)] = 1;
        }
    }
    for (const { move } of reserve) {
        const a = move.pieceToAdd;
        if (a?.type === 'ring' ? !(rings & (1 << index[move.station!]))
            : a?.type !== 'arrow' || !arrows[kind(a.fromStation, a.toStation, a.color)]) continue;
        const proof = checkForcedFinish(state, moves.indexOf(move), check);
        if (proof.status === 'forced') return proof;
    }
}
