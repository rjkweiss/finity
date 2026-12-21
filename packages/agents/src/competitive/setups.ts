import type { MoveAction } from '@finity/engine';
import type { Evaluation } from './evaluate';
import type { Choice } from './policy';
import { checkForcedFinish } from './proof';
import { index, kind, popcount, routesFrom } from './routes';

/**
 * Look for a missing bridge or ring from every unoccupied starting post.
 * A quiet preparation may not help any route from today's base. Only return
 * a move after verifying a win by our next turn against ALL legal responses.
 */
export function proveBaseSetup(
    e: Evaluation, reserve: Choice[], moves: MoveAction[], check?: () => void,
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
