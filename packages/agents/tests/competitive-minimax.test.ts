import { describe, expect, it } from 'vitest';
import {
    applyMove,
    arrowCount,
    boardHash,
    createGame,
    legalMoves,
    type ArrowColor,
    type FinityGameState,
} from '@finity/engine';
import { checkForcedFinish as checkCompetitiveFinish } from '../src/competitive/proof';
import { minimax as competitiveMinimax } from '../src/competitive/minimax';
import { CompetitiveMinimaxAgent } from '../src/competitive/agent';
import { explainPosition as explainCompetitivePosition } from '../src/competitive/evaluate';
import {
    createBuiltinAgent,
    MCTSAgent,
    MinimaxAgent,
    HardAgent,
    MoveAbortedError,
} from '@finity/agents';
import { advantage, evaluatePosition } from '../src/competitive/evaluate';
import { Budget } from '../src/competitive/common';

// Orders belong to @finity/engine. No archive, server or parser is required.
const tony = {
    pattern: 'wwbbwbbb',
    indices: [
        99, 179, 142, 198, 108, 29, 191, 137, 176, 133, 157, 137, 130, 0, 116, 101, 0, 0, 0, 1, 0, 0, 0, 1, 86,
        118, 91, 0, 1, 0, 0,
    ],
    legal: 128,
};
const attack = {
    pattern: 'bwbbbwww',
    indices: [
        100, 174, 185, 158, 61, 151, 110, 121, 113, 31, 109, 119, 131, 157, 127, 138, 76, 107, 0, 0, 0, 79, 1, 0,
        0, 76, 0, 0, 0, 0, 119, 0, 76, 1, 113, 2, 115, 73, 109, 69, 1, 64, 0, 101, 0, 102, 1, 52,
    ],
    legal: 93,
};
const defense = {
    pattern: 'bwwwbbwb',
    indices: [
        100, 174, 124, 37, 126, 37, 169, 137, 132, 106, 98, 34, 139, 127, 0, 0, 0, 103, 47, 108, 105, 140, 116,
        129, 45, 126, 2, 131, 1, 128, 101, 126, 0, 131, 1, 125, 108, 1, 0, 34, 112, 104, 99, 2, 0, 0, 0, 0, 1,
        107, 71, 0, 112, 87, 87,
    ],
    legal: 101,
};

function start(pattern = 'wwbbwbbb') {
    return createGame({ boardSize: 2, playerColors: ['cyan', 'yellow'] }, [...pattern] as ArrowColor[]);
}
function replay({ pattern, indices, legal }: typeof tony) {
    let state = start(pattern);
    for (const i of indices) state = applyMove(state, legalMoves(state)[i]);
    expect(legalMoves(state)).toHaveLength(legal);
    return state;
}
function context() {
    return { signal: new AbortController().signal, moveIndex: 0 };
}

describe('Competitive minimax integration', () => {
    it('keeps the experimental agent separate from the current built-ins', () => {
        for (const level of ['easy', 'medium'] as const) {
            expect(createBuiltinAgent(level, 2)).toBeInstanceOf(MinimaxAgent);
            expect(createBuiltinAgent(level, 3)).toBeInstanceOf(MCTSAgent);
            expect(createBuiltinAgent(level, 4)).toBeInstanceOf(MCTSAgent);
        }
        for (const n of [2, 3, 4]) {
            expect(createBuiltinAgent('hard', n)).toBeInstanceOf(HardAgent);
            // @ts-expect-error The historical identifier is also rejected at runtime.
            expect(() => createBuiltinAgent('competitive', n)).toThrow(/Unknown difficulty/);
        }
    });
    it('returns a legal action for the caller with no mutation', async () => {
        const state = start(),
            before = structuredClone(state);
        const agent = new CompetitiveMinimaxAgent({ maxNodes: 550 });
        const move = await agent.move('cyan', state, context());
        expect(legalMoves(state)).toContainEqual(move);
        expect(move.pieceToAdd).toMatchObject({ slotId: 29, fromStation: 'N', toStation: 'NE' });
        expect(state).toEqual(before);
        expect(competitiveMinimax(state, { maxNodes: 550 }).stats).toMatchObject({
            depth: 4,
            nodes: 550,
            stop: 'nodes',
        });
    });
    it('rejects wrong turns, larger tables and cancelled turns', async () => {
        const agent = new CompetitiveMinimaxAgent({ maxNodes: 0 });
        const state = start();
        await expect(agent.move('yellow', state, context())).rejects.toThrow(/Wrong seat/);
        const larger = createGame({ boardSize: 3, playerColors: ['cyan', 'yellow', 'red'] }, state.pathPattern);
        await expect(agent.move('cyan', larger, context())).rejects.toThrow(/two-player/);
        expect(() => competitiveMinimax(larger)).toThrow(/two seats/);
        const controller = new AbortController();
        controller.abort({ kind: 'new-game' });
        const move = agent.move('cyan', state, { signal: controller.signal, moveIndex: 0 });
        await expect(move).rejects.toBeInstanceOf(MoveAbortedError);
        await expect(move).rejects.toMatchObject({ reason: { kind: 'new-game' } });
    });
    it('finds the winning ring at SW and lets the engine confirm the result', async () => {
        const s = replay(tony);
        const b = competitiveMinimax(s, { maxNodes: 550 });
        expect(b).toMatchObject({
            score: 9999,
            stats: { stop: 'win', depth: 1 },
            move: { type: 'place', station: 'SW', pieceToAdd: { color: 'yellow', type: 'ring', size: 's' } },
        });
        expect(applyMove(s, b.move).winners[0]).toBe('yellow');
        expect(await new CompetitiveMinimaxAgent().move('yellow', s, context())).toEqual(b.move);
    });
    it('proves the slot 29 setup and replays the sample line by legal index', () => {
        let s = replay(attack);
        const b = competitiveMinimax(s, { maxNodes: 550 });
        expect(b).toMatchObject({
            score: 9997,
            stats: { stop: 'proven', depth: 3 },
            proof: { legalReplies: 119, repliesChecked: 119, status: 'forced' },
        });
        expect(b.move.pieceToAdd).toMatchObject({ type: 'arrow', slotId: 29, fromStation: 'NE', toStation: 'N' });
        expect(b.proof?.indices).toEqual([80, 0, 2]);
        for (const [i, move] of b.line.entries()) {
            expect(legalMoves(s)[b.proof!.indices[i]]).toEqual(move);
            s = applyMove(s, move);
        }
        expect(s.winners[0]).toBe('cyan');
    });
    it('refutes a forced ring threat by reversing slot 1 at the 20-arrow threshold', () => {
        const s = replay(defense);
        const legal = legalMoves(s);
        expect(arrowCount(s)).toBe(20);
        expect(
            legal
                .filter((m) => m.type === 'remove' && m.pieceToRemove?.type === 'blocker')
                .map((m) => (m.pieceToRemove?.type === 'blocker' ? m.pieceToRemove.slotId : undefined))
                .sort()
        ).toEqual([47, 56]);
        const b = competitiveMinimax(s, { maxNodes: 550 });
        expect(b.move.pieceToAdd).toMatchObject({ slotId: 1, fromStation: 'C', toStation: 'N' });
        expect(legal[51]).toMatchObject({ type: 'remove', pieceToRemove: { type: 'blocker', slotId: 56 } });
        const threat = (child: FinityGameState) => {
            const id = legalMoves(child).findIndex(
                (m) => m.station === 'NW' && m.pieceToAdd?.type === 'ring' && m.pieceToAdd.size === 'l'
            );
            return checkCompetitiveFinish(child, id);
        };
        expect(threat(applyMove(s, legal[51]))).toMatchObject({
            status: 'forced',
            legalReplies: 105,
            repliesChecked: 105,
        });
        expect(threat(applyMove(s, b.move)).status).toBe('refuted');
    });
    it('preserves the last complete depth and provides a zero-time fallback', () => {
        const s = start();
        const stopped = competitiveMinimax(s, { maxNodes: 19 });
        const complete = competitiveMinimax(s, { maxDepth: 1 });
        expect(stopped.stats).toMatchObject({ depth: 1, nodes: 19, stop: 'nodes' });
        expect(stopped.move).toEqual(complete.move);
        expect(stopped.score).toBe(complete.score);
        const zero = competitiveMinimax(s, { timeMs: 0 });
        expect(zero.stats.stop).toBe('time');
        expect(legalMoves(s)).toContainEqual(zero.move);
    });
    it('matches the maximum of all 214 direct one-move evaluations', () => {
        const s = start(),
            list = legalMoves(s);
        const b = competitiveMinimax(s, { maxDepth: 1, width: 0, extensions: 0 });
        const score = Math.max(...list.map((m) => advantage(evaluatePosition(applyMove(s, m)), 0)));
        expect(b.stats.nodes).toBe(214);
        expect(b.score).toBeCloseTo(score, 9);
        expect(advantage(evaluatePosition(applyMove(s, b.move)), 0)).toBeCloseTo(score, 9);
    });
    it('does not reuse draw history through the evaluation cache', () => {
        const s = start(),
            child = applyMove(s, competitiveMinimax(s, { maxNodes: 1 }).move);
        const clock = new Budget(child, 'minimax', { maxNodes: 20 });
        const original = clock.evaluate(child);
        const risk = { ...child, turnsSinceRingChange: 19 };
        const later = clock.evaluate(risk);
        expect(clock.result.stats.transpositions).toBe(1);
        expect(advantage(later, 0)).toBeCloseTo(advantage(evaluatePosition(risk), 0), 10);
        expect(advantage(later, 0)).not.toBe(advantage(original, 0));
    });
    it('avoids a void under a custom repetition limit', () => {
        const s = start('bbwwbbww');
        const first = competitiveMinimax(s, { maxNodes: 1 }).move;
        s.positionCounts = { [boardHash(applyMove(s, first))]: 1 };
        s.config.repetitionLimit = 2;
        expect(applyMove(s, first).endReason).toBe('repetition');
        const safer = competitiveMinimax(s, { maxNodes: 1 });
        expect(applyMove(s, safer.move).endReason).not.toBe('repetition');
    });
    it('reports per-seat weights separately from search and optional narrow-window probes', () => {
        const s = start();
        const first = explainCompetitivePosition(s, { plan: 1.2 })[0];
        expect(first.components?.plan.weight).toBe(1.2);
        const opts = { maxDepth: 3, width: 5, rootWidth: 7 };
        const pvs = competitiveMinimax(s, { ...opts, pvs: true });
        const normal = competitiveMinimax(s, opts);
        expect(pvs.stats.pvs?.probes).toBeGreaterThan(0);
        expect(pvs.score).toBeCloseTo(normal.score, 9);
        expect(pvs.move).toEqual(normal.move);
    });
});
