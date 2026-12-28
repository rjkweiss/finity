import { describe, it, expect } from 'vitest';
import {
    applyMove,
    basePostStation,
    boardHash,
    computeZobristHash,
    createGame,
    currentPlayer,
    getSlotInterferences,
    legalMoves,
    longestLegalPathLength,
    START_STATIONS,
    STATION_SLOTS,
    stationControlledBy,
    type ArrowColor,
    type FinityGameState,
    type PlayerColor,
    type StationName,
} from '@finity/engine';
import {
    hardSearch,
    mcts,
    type MctsResult,
    explainPosition,
    MCTSAgent,
    MoveAbortedError,
} from '../src';
import { evaluatePosition } from '../src/search/evaluate';
import { stationPreference, secondSeatPreference } from '../src/ai-mcts';
import { order } from '../src/search/policy';
import { utilities } from '../src/search/utility';

function context() {
    return { signal: new AbortController().signal, moveIndex: 0 };
}
function turnSeed(seed: number, played: number) {
    return (Math.imul(seed, 1327217885) + played * 31337) >>> 0;
}
function verifyLine(s: FinityGameState, r: MctsResult) {
    expect(r.move).toEqual(r.line[0]);
    for (const move of r.line) {
        expect(legalMoves(s)).toContainEqual(move);
        s = applyMove(s, move);
    }
}

// Zero-based legalMoves indices for this engine. No archive or server is needed.
const colors: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];
function start(n: 2 | 3 | 4, pattern = 'bbwwbbww') {
    return createGame({ boardSize: n, playerColors: colors.slice(0, n) }, pattern.split('') as ArrowColor[]);
}

function bridge(s: FinityGameState, from: StationName, to: StationName, color: ArrowColor) {
    const slots = STATION_SLOTS[from][to]!;
    const slotId = [slots.C, slots.L, slots.R].find(
        (i) => !s.board.slots[i].contains && !s.board.slots[i].blocked
    )!;
    if (slotId == null) throw new Error('Fixture has no available slot');
    s.board.slots[slotId].contains = { type: 'arrow', fromStation: from, toStation: to, color, slotId };
    for (const id of getSlotInterferences(slotId)) s.board.slots[id].blocked = true;
}

function rings(s: FinityGameState, name: StationName, n: number, color: PlayerColor = 'cyan') {
    const st = s.board.stations[name];
    for (let i = 0; i < n; i++) st.rings[i] = { type: 'ring', size: (['s', 'm', 'l'] as const)[i], color };
}

// Leave no free parallel channel. Otherwise placing a counter-arrow can
// win without reversing the existing one. Reuse blockers from the setup.
function closeParallelSlots(s: FinityGameState, end: StationName) {
    const ids = Object.values(STATION_SLOTS[end].C!);
    for (const id of ids) {
        const target = s.board.slots[id];
        if (target.contains || target.blocked) continue;
        const source = s.board.slots.find((x) => !ids.includes(x.id) && x.contains?.type === 'blocker');
        if (source?.contains?.type !== 'blocker') throw new Error('No blocker for this fixture');
        target.contains = { ...source.contains, slotId: id };
        source.contains = null;
    }
}

/**
 * Static tactical fixture. The path is N-NE-E-NE-E-NE-E-SE-C. The NE/E
 * crossings are reused, the two stacks each supply three intermediate visits.
 */
function puzzle(n: 2 | 3 | 4, gap: 'ring' | 'bridge' | 'reverse' | 'base') {
    const s = start(n, 'bwbwbwbw');
    const home = basePostStation(s, 'cyan')!;
    s.board.stations[home].basePost = null;
    s.board.stations[gap === 'base' ? 'NW' : 'N'].basePost = 'cyan';
    bridge(s, 'N', 'NE', 'b');
    bridge(s, 'NE', 'E', 'w');
    bridge(s, 'E', 'NE', 'b');
    bridge(s, 'E', 'SE', 'b');
    if (gap === 'reverse') {
        bridge(s, 'C', 'SE', 'w');
        closeParallelSlots(s, 'SE');
    } else if (gap !== 'bridge') bridge(s, 'SE', 'C', 'w');
    rings(s, 'NE', 3);
    rings(s, 'E', 3);
    if (gap !== 'ring') rings(s, 'SE', 1);
    // This is a midgame. The actual previous action is immaterial, except for
    // first-move and replacement restrictions.
    s.moveHistory = [
        {
            move: { type: 'place', station: 'E', pieceToAdd: s.board.stations.E.rings[2]! },
            color: 'cyan',
            timestamp: 0,
            moveIndex: 0,
        },
    ];
    s.zobristHash = computeZobristHash(s);
    return s;
}

function play(s: FinityGameState, indices: number[]) {
    return indices.reduce((board, i) => applyMove(board, legalMoves(board)[i]), s);
}

describe('Multiplayer tree search', () => {
    for (const n of [3, 4] as const) {
        it('returns a repeatable legal action for ' + n + ' seats and leaves the board intact', async () => {
            const state = start(n, 'bbwbbwbb');
            const copy = structuredClone(state);
            const opts = { iterations: 24, seed: 42 };
            const move = await new MCTSAgent(opts).move('cyan', state, context());
            const result = mcts(state, opts);
            expect(result.algorithm).toBe('mcts');
            expect(result.move).toEqual(move);
            expect(move.pieceToAdd).toMatchObject({ slotId: n === 3 ? 63 : 18 });
            expect(result.stats).toMatchObject({
                stop: 'iterations',
                iterations: 24,
                depth: 4,
                nodes: 24,
                legalMoves: n === 3 ? 144 : 140,
            });
            expect(result.alternatives[0].visits).toBe(n === 3 ? 9 : 16);
            expect(state).toEqual(copy);
            expect(explainPosition(state).map((a) => a.base)).toEqual(START_STATIONS[n]);
            verifyLine(state, result);
        });
    }
    it('widens the root independently of the reply limit', () => {
        const s = start(4, 'bbwbbwbb');
        const opts = { iterations: 96, seed: 42 };
        const stock = mcts(s, opts);
        const explicit = mcts(s, { ...opts, rootWidening: 1.35, replyWidening: 1.2, exploration: 1.05 });
        expect(explicit.alternatives).toEqual(stock.alternatives);
        expect(explicit.line).toEqual(stock.line);
        expect(stock.stats.rootMovesVisited).toBe(16);
        const wide = mcts(s, { ...opts, rootWidening: 2.7, replyWidening: 0.65 });
        expect(wide.stats.rootMovesVisited).toBe(29);
        expect(wide.stats.rootMovesRevisited).toBeGreaterThan(0);
        expect(wide.stats.rootMovesRevisited).toBeLessThanOrEqual(29);
        expect(wide.alternatives).toHaveLength(8);
        const fixed = mcts(s, { iterations: 16, rootWidening: 0, replyWidening: 0 });
        const spread = mcts(s, { iterations: 16, rootWidening: 0, replyWidening: 4 });
        expect(fixed.stats.rootMovesVisited).toBe(3);
        expect(spread.stats.rootMovesVisited).toBe(3);
        expect(fixed.stats.depth).toBeGreaterThan(spread.stats.depth);
        expect(mcts(s, { timeMs: 0 }).stats).toMatchObject({ rootMovesVisited: 0, rootMovesRevisited: 0 });
        verifyLine(s, wide);
    }, 20000);
    it('rejects the wrong turn, wrong board and cancellation', async () => {
        const agent = new MCTSAgent({ iterations: 1 });
        const s = start(3);
        await expect(agent.move('red', s, context())).rejects.toThrow(/Wrong seat/);
        await expect(agent.move('cyan', start(2), context())).rejects.toThrow(/three- or four-player/);
        expect(() => mcts({ ...s, config: { ...s.config, boardSize: 4 } })).toThrow(/matching/);
        expect(() => mcts(s, { iterations: 1.1 })).toThrow(/iterations/);
        for (const value of [-1, NaN, Infinity, 101]) {
            expect(() => mcts(s, { rootWidening: value })).toThrow(/rootWidening/);
            expect(() => mcts(s, { replyWidening: value })).toThrow(/replyWidening/);
        }
        expect(() => mcts(s, { rolloutPlies: 65 })).toThrow(/rolloutPlies/);
        expect(() => mcts(s, { weights: { safety: Infinity } })).toThrow(/safety/);
        const controller = new AbortController();
        controller.abort({ kind: 'new-game' });
        await expect(agent.move('cyan', s, { signal: controller.signal, moveIndex: 0 })).rejects.toBeInstanceOf(
            MoveAbortedError
        );
    });
    it('takes the next place for Yellow and continues with Red', () => {
        const s = play(
            start(3, 'bbwwwwbw'),
            [
                122, 160, 196, 193, 111, 145, 0, 0, 0, 176, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 120, 146, 165, 1, 199,
                0, 171, 1, 1, 1, 1, 128, 18, 122, 137, 0, 150, 149,
            ]
        );
        expect(currentPlayer(s)).toBe('yellow');
        const r = mcts(s, { iterations: 96 });
        expect(r.stats).toMatchObject({ stop: 'win', depth: 1, iterations: 0, legalMoves: 154 });
        expect(r.stats).toMatchObject({ rootMovesVisited: 0, rootMovesRevisited: 0 });
        expect(r.move.pieceToAdd).toMatchObject({
            type: 'arrow',
            slotId: 4,
            fromStation: 'NE',
            toStation: 'C',
            color: 'w',
        });
        const next = applyMove(s, r.move);
        expect(next.winners).toEqual(['yellow']);
        expect(currentPlayer(next)).toBe('red');
        expect(next.playStatus).toBe('playing');
        expect(legalMoves(next)).toContainEqual(mcts(next, { iterations: 12 }).move);
    });
    it('Red cuts Cyan’s route without assuming that Purple will help', () => {
        const s = play(
            start(4, 'bbbbbbww'),
            [
                104, 184, 194, 246, 0, 333, 213, 0, 236, 0, 306, 217, 295, 157, 0, 204, 0, 152, 0, 262, 0, 245, 0, 0,
                0, 0, 1, 0, 0, 258, 0, 0, 0, 0, 0, 206, 0, 0, 0, 192, 0, 0, 175, 57, 0, 0, 18, 45, 115, 0, 8, 56, 154,
                0, 138, 63, 107, 176, 139, 54, 160, 179, 178, 52, 131, 167, 0, 54, 0, 149, 163, 57, 175, 88, 165, 0,
                168, 142, 151, 0, 154, 0,
            ]
        );
        expect(currentPlayer(s)).toBe('red');
        const r = mcts(s, { iterations: 96, seed: 42 });
        expect(r.stats).toMatchObject({ stop: 'iterations', depth: 7, iterations: 96, legalMoves: 165 });
        expect(r.stats).toMatchObject({ rootMovesVisited: 16, rootMovesRevisited: 1 });
        expect(r.move).toMatchObject({
            type: 'replace',
            pieceToAdd: { slotId: 23, fromStation: 'N', toStation: 'FNW' },
        });
        // Repeating this reversal is the only move that can keep Cyan from finishing.
        const learned = hardSearch(s, { iterations: 96, seed: 42, retryCost: 1.5 });
        expect(learned.move).toEqual(r.move);
        expect(r.score).toBeCloseTo(0.309336, 5);
        expect(r.alternatives[0].visits).toBe(81);
        const next = applyMove(s, r.move);
        expect(currentPlayer(next)).toBe('purple');
        expect(legalMoves(next)).toHaveLength(87);
        verifyLine(s, r);
    }, 20000);
});

describe('engine restrictions, later places and voids', () => {
    it('follows the engine when two leaders trigger the multiplayer restriction', () => {
        const s = start(4, 'bbwwbbww');
        for (const [a, b, c, color] of [
            ['NE', 'E', 'SE', 'yellow'],
            ['SW', 'W', 'NW', 'purple'],
        ] as const) {
            bridge(s, a, b, 'b');
            bridge(s, b, c, 'b');
            bridge(s, c, b, 'w');
            rings(s, b, 1, color);
            rings(s, c, 1, color);
        }
        s.moveHistory = [
            {
                color: 'purple',
                timestamp: 0,
                moveIndex: 0,
                move: { type: 'place', station: 'NW', pieceToAdd: s.board.stations.NW.rings[0]! },
            },
        ];
        s.zobristHash = computeZobristHash(s);
        for (const leader of ['yellow', 'purple'] as const) {
            expect(longestLegalPathLength(s, leader) - longestLegalPathLength(s, 'cyan')).toBeGreaterThan(2);
        }
        const restricted = legalMoves(s);
        expect(restricted.length).toBeLessThan(legalMoves({ ...s, winners: ['purple'] }).length);
        const result = mcts(s, { iterations: 32 });
        expect(restricted).toContainEqual(result.move);
    });
    it('keeps competing for second when every action gives up first', () => {
        // Three-player draw 1027, just before Yellow previously chose repetition.
        let s = start(3, 'bwbwwwbb');
        for (const i of [
            118, 158, 194, 189, 113, 141, 0, 0, 0, 0, 0, 0, 0, 120, 0, 0, 196, 0, 0, 1, 0, 0, 193, 25, 75, 1, 80, 0,
            0, 146, 163, 188, 0, 155, 97, 0, 148, 150, 104, 0, 46, 139, 95, 134, 94, 0, 87, 125, 95, 0, 0, 0, 124,
            1, 120, 126, 0, 52, 121, 0, 90, 117, 114, 0, 122, 81, 112, 84, 105, 0, 109, 56, 97, 98, 102, 101, 99,
            74, 0, 105, 2, 85, 104, 74, 0, 105, 2, 85,
        ])
            s = applyMove(s, legalMoves(s)[i]);
        expect(currentPlayer(s)).toBe('yellow');
        expect(legalMoves(s)).toHaveLength(116);
        const options = { iterations: 96, seed: turnSeed(1027, s.moveHistory.length) };
        const old = mcts(s, { ...options, avoidVoids: false });
        expect(applyMove(s, old.move).endReason).toBe('repetition');
        const result = mcts(s, options);
        const next = applyMove(s, result.move);
        expect(next.endReason).not.toBe('repetition');
        expect(next.playStatus).toBe('playing');
        expect(result.alternatives.every((a) => applyMove(s, a.move).endReason !== 'repetition')).toBe(true);
    });
    it('still returns a legal MCTS action if the rules void every choice', () => {
        const s = start(3);
        s.config.repetitionLimit = 1;
        const result = mcts(s, { iterations: 4 });
        expect(legalMoves(s)).toContainEqual(result.move);
        expect(applyMove(s, result.move).endReason).toBe('repetition');
    });
    it.each([3, 4] as const)('rejects a void even if the winner array grew with %i seats', (n) => {
        // Synthetic counter, as in a hand-assembled position passed to the API.
        const s = puzzle(n, 'ring');
        s.config.repetitionLimit = 2;
        const move = mcts(s, { iterations: 1 }).move;
        s.positionCounts = { [boardHash(applyMove(s, move))]: 1 };
        const voided = applyMove(s, move);
        expect(voided.winners[0]).toBe('cyan');
        expect(voided.endReason).toBe('repetition');
        const result = mcts(s, { iterations: 4 });
        expect(result.stats.stop).not.toBe('win');
        expect(applyMove(s, result.move).endReason).not.toBe('repetition');
    });
    it('keeps competing for the next available place and skips a finished seat', () => {
        const s = puzzle(4, 'reverse');
        s.winners = ['yellow'];
        s.zobristHash = computeZobristHash(s);
        const result = mcts(s, { iterations: 1 });
        expect(result.stats.stop).toBe('win');
        expect(result.score).toBe(1);
        const next = applyMove(s, result.move);
        expect(next.winners).toEqual(['yellow', 'cyan']);
        expect(next.turnIndex).toBe(2);
        expect(next.playStatus).toBe('playing');
    });
    it('blocks a win by the next active player when a finished player sits in between', () => {
        const s = puzzle(4, 'bridge');
        s.winners = ['purple'];
        s.turnIndex = 2;
        s.zobristHash = computeZobristHash(s);
        const choice = mcts(s, { iterations: 16 });
        const next = applyMove(s, choice.move);
        expect(next.turnIndex).toBe(0);
        expect(next.winners).toEqual(['purple']);
        expect(legalMoves(next).some((m) => applyMove(next, m).winners[1] === 'cyan')).toBe(false);
    });
});

// Tournament 3/1225/0/greedy before Cyan's 17th move.
function position() {
    return play(
        start(3, 'wwwbwbbb'),
        [
            105, 143, 181, 244, 258, 245, 0, 0, 0, 64, 0, 46, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 141, 0, 204,
            148, 155, 0, 0, 170, 187, 0, 0, 104, 188, 0, 186, 187, 133, 155, 168, 155, 157, 95, 126,
        ]
    );
}

describe('a win two seats away', () => {
    it('keeps the root ordering and line consistent with the selected defense', () => {
        const s = position();
        const options = { iterations: 96, seed: turnSeed(1225, 48) };
        const original = mcts(s, { ...options, coverThreats: false });
        const defended = mcts(s, { ...options, coverThreats: true });
        expect(original.move.pieceToAdd).toMatchObject({ type: 'arrow', slotId: 71 });
        expect(defended.cover).toEqual({ original: original.move, rank: 2, threats: ['red'] });
        expect(defended.move.pieceToAdd).toMatchObject({ type: 'arrow', slotId: 59 });
        const learned = hardSearch(s, options);
        expect(learned.move).toEqual(defended.move);
        expect(learned.line[0]).toEqual(learned.move);
        expect(defended.move).toEqual(defended.line[0]);
        expect(defended.alternatives[0]).toEqual(original.alternatives[1]);
        expect(defended.alternatives[1]).toEqual(original.alternatives[0]);
        expect(defended.score).toBe(defended.alternatives[0].score);
        expect(defended.stats.iterations).toBe(96);
        expect(currentPlayer(s)).toBe('cyan');
    });

    it('changes the leader only after attributing every reply and finding a verified escape', () => {
        const s = position();
        const r = mcts(s, { iterations: 96, seed: turnSeed(1225, 48), verifyDefense: true });
        expect(r.cover).toMatchObject({ rank: 2, threats: ['red'], verified: { replies: 111, awards: 2 } });
        expect(r.move.pieceToAdd).toMatchObject({ type: 'arrow', slotId: 59 });
        expect(r.alternatives[0].move).toEqual(r.line[0]);
        expect(r.alternatives[1].move).toEqual(r.cover?.original);
        const after = applyMove(s, r.move);
        const witness = r.cover!.verified!.witness;
        expect(legalMoves(after)).toContainEqual(witness);
        const held = applyMove(after, witness);
        expect(held.winners).toEqual([]);
        expect(held.endReason).not.toBe('repetition');
        expect(legalMoves(held).every((m) => applyMove(held, m).winners[0] !== 'red')).toBe(true);
        expect(r.stats.iterations).toBe(96);
    }, 20_000);

    it('allows the next seat to handle a threat with even one legal way out', () => {
        // 3/1031/1/greedy. Of 160 replies, 155 allow a finish. Five avoid it.
        const s = play(
            start(3, 'wwbwbbww'),
            [
                119, 159, 195, 190, 114, 142, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 168, 117, 128, 0,
                99, 0, 161, 173, 128, 160, 1, 164, 0,
            ]
        );
        const opts = { iterations: 96, seed: turnSeed(1031, 37) };
        const normal = mcts(s, opts);
        const verified = mcts(s, { ...opts, verifyDefense: true });
        const broad = mcts(s, { ...opts, coverThreats: true, verifyDefense: true });
        expect(verified.move).toEqual(normal.move);
        expect(verified.cover).toBeUndefined();
        expect(broad.move).not.toEqual(normal.move);
        expect(broad.cover?.verified).toBeUndefined();
    }, 20_000);

    it('keeps the MCTS leader when one intervening move would award the hero first', () => {
        const s = play(
            start(4, 'bbwbwbww'),
            [
                110, 200, 210, 258, 283, 303, 0, 206, 0, 0, 2, 0, 0, 165, 1, 0, 0, 295, 279, 0, 0, 1, 131, 0, 0, 1, 0,
                0, 0, 1, 0, 104, 0, 3, 0, 188, 236, 0, 0, 0, 0, 0, 0, 277, 233, 0, 0, 0, 206, 171, 63, 182, 43, 233,
                0, 129, 51, 226, 115, 125, 0, 216, 126, 120, 61, 139, 201, 200, 0, 172, 200, 179, 196, 0, 197, 0, 198,
                101, 182,
            ]
        );
        const checked = mcts(s, { iterations: 96, seed: turnSeed(1024, 79), verifyDefense: true });
        expect(checked.cover).toBeUndefined();
        expect(checked.move).toEqual(legalMoves(s)[133]);
        const after = applyMove(s, checked.move);
        const replies = legalMoves(after);
        expect(replies.length).toBe(197);
        expect(replies.filter((r) => applyMove(after, r).winners[0] === 'purple')).toHaveLength(1);
    }, 30_000);

    it('can find a usable lower-ranked choice at a four-player table', () => {
        // 4/1221/3/greedy. Only the eighth candidate allows an intervention.
        const s = play(
            start(4, 'bwbwbwww'),
            [
                94, 200, 196, 260, 315, 313, 313, 203, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 292, 0, 0, 0, 185, 0,
                0, 0, 162, 0, 211, 156, 77, 117, 0, 0, 91, 0, 224, 223, 0, 158, 0, 231, 103, 151, 71, 0, 102, 227,
                226, 98, 103, 151, 0, 0, 102, 222, 225, 98, 0, 150, 205, 0, 102, 223, 0, 230, 0, 152, 65, 201, 101,
                221, 0, 225, 108, 149, 65, 0, 101, 218, 0, 0, 54, 219, 65, 0, 94, 207, 0, 108, 69, 136, 182, 76, 79,
                187, 0, 199, 59, 118, 65, 0, 73,
            ]
        );
        const checked = mcts(s, { iterations: 96, seed: turnSeed(1221, 107), verifyDefense: true });
        expect(checked.cover).toMatchObject({
            rank: 8,
            threats: ['yellow'],
            verified: { replies: 195, awards: 2 },
        });
        expect(checked.move.pieceToAdd).toMatchObject({ type: 'arrow', slotId: 27 });
        expect(checked.cover?.original).toEqual(legalMoves(s)[187]);
        expect(checked.line[0]).toEqual(checked.move);
    }, 30_000);

    it('preserves immediate finishes and legal fallbacks with verification enabled', () => {
        const win = mcts(puzzle(3, 'bridge'), { iterations: 16, verifyDefense: true });
        expect(win.stats.stop).toBe('win');
        expect(win.cover).toBeUndefined();
        const s = position();
        const interrupted = mcts(s, { timeMs: 0, verifyDefense: true });
        expect(interrupted.stats.stop).toBe('time');
        expect(interrupted.cover).toBeUndefined();
        expect(legalMoves(s)).toContainEqual(interrupted.move);
    });
});

describe('three-player second turn experiment', () => {
    for (const to of ['N', 'SW', 'FNW'] as const) {
        it('conditions the prior on the opening to ' + to, () => {
            const s = start(3, 'wbbwbwwb');
            const opening = legalMoves(s).find(
                ({ pieceToAdd: x }) =>
                    x?.type === 'arrow' && x.color === 'w' && x.fromStation === 'NW' && x.toStation === to
            )!;
            expect(opening).toBeDefined();
            expect(secondSeatPreference(s, opening)).toBe(0);
            const next = applyMove(s, opening);
            const boosted = legalMoves(next).filter((m) => secondSeatPreference(next, m) > 0);
            expect(boosted.length > 0).toBe(to !== 'FNW');
            for (const m of boosted) {
                expect(m.pieceToAdd).toMatchObject({ type: 'arrow', fromStation: 'NE', toStation: 'SE', color: 'w' });
                const later = applyMove(next, m);
                expect(legalMoves(later).every((r) => !secondSeatPreference(later, r))).toBe(true);
            }
            const options = { iterations: 20, seed: 23 };
            const original = mcts(next, options);
            const trial = mcts(next, { ...options, secondSeatReply: true });
            if (to === 'FNW') expect(original.alternatives).toEqual(trial.alternatives);
            else expect(original.alternatives).not.toEqual(trial.alternatives);
        });
    }
});

describe('four-player opening preference', () => {
    for (const seat of [1, 3]) {
        it(
            'compares three replies to a contested station for seat ' + (seat + 1),
            () => {
                let s = start(4, 'bbwwwwbw');
                // The first five or seven actions of the 1003 Match vs Fast game.
                for (const i of [100, 190, 196, 244, 0, 177, 0].slice(0, seat + 4)) {
                    s = applyMove(s, legalMoves(s)[i]);
                }
                const hub = seat === 1 ? 'N' : 'S';
                const rival = s.config.playerColors[seat - 1];
                const options = { iterations: 96, seed: turnSeed(1003, seat + 4) };
                const outside = mcts(s, { ...options, contestedReply: 'outside' });
                const ring = mcts(s, { ...options, contestedReply: 'ring' });
                const cut = mcts(s, { ...options, contestedReply: 'cut' });
                expect(mcts(s, options).move).toEqual(cut.move);
                const noPreference = { ...options, iterations: 16, openingStations: false };
                expect(mcts(s, { ...noPreference, contestedReply: 'outside' }).alternatives).toEqual(
                    mcts(s, noPreference).alternatives
                );
                expect(outside.move.pieceToAdd).toMatchObject({
                    type: 'arrow',
                    toStation: seat === 1 ? 'FNE' : 'FSW',
                });
                expect(ring.move).toMatchObject({ station: hub, pieceToAdd: { type: 'ring', size: 'm' } });
                const stack = applyMove(s, ring.move);
                expect(stationControlledBy(stack.board.stations[hub])).toBe(rival);
                expect(cut.move.pieceToRemove).toMatchObject({ type: 'arrow', toStation: hub });
                const removed = applyMove(s, cut.move);
                expect(removed.board.stations[hub].rings[0]).toBeNull();
                expect(stationControlledBy(s.board.stations[hub])).toBe(rival);
            },
            20_000
        );
    }

    it('keeps the ordinary priors when the reply is too late or the entry is protected', () => {
        const s = start(4);
        s.turnIndex = 1;
        bridge(s, 'NW', 'N', 'b');
        bridge(s, 'NE', 'N', 'b');
        rings(s, 'N', 1, 'cyan');
        const same = () => {
            s.zobristHash = computeZobristHash(s);
            const e = evaluatePosition(s);
            const moves = legalMoves(s);
            expect(moves.length).toBeGreaterThan(0);
            for (const policy of ['cut', 'ring'] as const) {
                expect(moves.map((m) => stationPreference(e, m, policy))).toEqual(
                    moves.map((m) => stationPreference(e, m, 'outside'))
                );
            }
        };
        s.moveHistory = Array(9).fill({ color: 'cyan', move: { type: 'place' } });
        same();
        s.moveHistory.length = 5;
        bridge(s, 'N', 'NW', 'b');
        same();
    });

    it('rejects an unrecognized contest policy', () => {
        expect(() => mcts(start(4), { contestedReply: 'unknown' as 'cut' })).toThrow(/contestedReply/);
    });

    for (const seat of [0, 1, 2, 3]) {
        it('respects the initial post, first indicator and turn for seat ' + seat, () => {
            const s = start(4, 'wbbwbwwb');
            s.turnIndex = seat;
            s.zobristHash = computeZobristHash(s);
            const evaluation = evaluatePosition(s);
            const high = legalMoves(s).filter((m) => stationPreference(evaluation, m) > 0);
            expect(high.length).toBeGreaterThan(0);
            for (const move of high) {
                expect(move.pieceToAdd).toMatchObject({
                    type: 'arrow',
                    fromStation: START_STATIONS[4][seat],
                    toStation: seat < 2 ? 'N' : 'S',
                    color: 'w',
                });
            }
        });
    }

    it('prefers an outside station when another player owns the high point', () => {
        const s = start(4);
        bridge(s, 'NE', 'N', 'b');
        rings(s, 'N', 1, 'yellow');
        s.zobristHash = computeZobristHash(s);
        const e = evaluatePosition(s);
        const favored = legalMoves(s).filter((m) => stationPreference(e, m) > 0);
        expect(favored.length).toBeGreaterThan(0);
        expect(favored.every((m) => m.pieceToAdd?.type === 'arrow' && m.pieceToAdd.toStation === 'FNW')).toBe(
            true
        );
    });

    it('rewards forming a pair, never reversing the only exit to make one', () => {
        const s = start(4);
        bridge(s, 'NW', 'N', 'b');
        s.zobristHash = computeZobristHash(s);
        const e = evaluatePosition(s);
        const choices = legalMoves(s).filter(
            ({ pieceToAdd: a }) =>
                a?.type === 'arrow' && a.fromStation === 'N' && a.toStation === 'NW' && a.color === 'b'
        );
        expect(choices.some((m) => m.type === 'place')).toBe(true);
        expect(choices.some((m) => m.type === 'replace')).toBe(true);
        for (const m of choices) expect(stationPreference(e, m) > 0).toBe(m.type === 'place');
    });

    it('can be disabled and leaves three-player decisions identical', () => {
        const s = start(3);
        const opts = { iterations: 20, seed: 5 };
        expect(mcts(s, opts).alternatives).toEqual(mcts(s, { ...opts, openingStations: false }).alternatives);
        const four = start(4);
        const enabled = mcts(four, opts);
        const disabled = mcts(four, { ...opts, openingStations: false });
        expect(enabled.stats.iterations).toBe(20);
        expect(disabled.stats.iterations).toBe(20);
        expect(enabled.alternatives).not.toEqual(disabled.alternatives);
    });
});

describe('multiplayer payoffs', () => {
    for (const n of [3, 4] as const) {
        it(`ranks the first reply by the next player's own utility with ${n} seats`, () => {
            let s = start(n, 'bbwwwwbw');
            for (const i of n === 3 ? [122] : [100, 190, 196, 244]) s = applyMove(s, legalMoves(s)[i]);
            const opts = { iterations: 7, rolloutPlies: 0 };
            // With these settings the seventh simulation adds the first grandchild.
            const result = mcts(s, { ...opts, scoreReplies: true });
            expect(result.line).toHaveLength(2);
            verifyLine(s, result);
            const next = applyMove(s, result.move);
            const head = order(evaluatePosition(next)).slice(0, 10);
            const ranked = head
                .map(({ move }) => {
                    const child = applyMove(next, move);
                    const score = utilities(next, child, () => evaluatePosition(child))[next.turnIndex];
                    return { move, score };
                })
                .sort((a, b) => b.score - a.score);
            expect(ranked[0].move).not.toEqual(head[0].move);
            expect(result.line[1]).toEqual(ranked[0].move);
            expect(mcts(s, opts).alternatives).toEqual(mcts(s, { ...opts, scoreReplies: false }).alternatives);
        });
    }

    it('values a first finish even while the remaining seats play on', () => {
        const s = puzzle(4, 'ring');
        const after = applyMove(s, mcts(s, { iterations: 1 }).move);
        expect(after.playStatus).toBe('playing');
        const u = utilities(s, after, () => evaluatePosition(after));
        expect(u[0]).toBeCloseTo(1);
        expect(Math.max(...u.slice(1))).toBeLessThan(0.2);
        const active = utilities(after, after, () => evaluatePosition(after));
        expect(active[0]).toBe(0);
        expect(Math.max(...active.slice(1))).toBeGreaterThan(0.2);
    });
    it('shares remaining places on a forced draw and treats repetition as void', () => {
        const s = start(3);
        const after: FinityGameState = { ...s, playStatus: 'over', endReason: 'forced_draw' };
        const never = (): never => {
            throw new Error('terminal result should not need a heuristic');
        };
        const draw = utilities(s, after, never);
        expect(draw[0]).toBe(draw[1]);
        expect(draw[1]).toBe(draw[2]);
        after.endReason = 'repetition';
        expect(utilities(s, after, never)).toEqual([0, 0, 0]);
        after.endReason = 'path_complete';
        after.ranking = [['red'], ['yellow', 'cyan']];
        const ranked = utilities(s, after, never);
        expect(ranked[2]).toBeCloseTo(1);
        expect(ranked[0]).toEqual(ranked[1]);
    });
});
