import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
    applyMove, createGame, legalMoves, type ArrowColor, type FinityGameState, type PlayerColor,
} from '@finity/engine';
import { defaultModel, hardSearch, inspectPosition } from '../src';
import opening from '../src/graph/opening.json';
import probe from '../../../tools/training-runner/response-probe.json';
import { returningBridge } from '../src/graph/bridge';
import { ResponseGuide, shouldRespond } from '../src/graph/response';
import { evaluatePosition } from '../src/search/evaluate';
import { order } from '../src/search/policy';

const colors: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];
// Real engine move indices from the two successful transfers on the same
// development pattern. The opponent need not play the same way after a fork.
const yellow = [104, 194, 200, 252, 155, 0, 214, 0, 0, 134, 303, 219, 0, 1, 0, 218, 130, 281, 0, 279, 208, 261, 0, 0, 251, 1];
const purple = [104, 188, 194, 252, 151, 0, 212, 0, 309, 163, 0, 184, 0, 160, 0, 1, 0, 267, 176, 275, 0, 0, 155, 273, 127, 0, 255, 1];
const recovery = [
    104, 194, 200, 248, 151, 0, 214, 0, 0, 132, 315, 219, 301, 165, 0, 208, 0, 0, 0, 274, 1, 0, 1, 1,
    0, 1, 0, 1, 0, 0, 0, 275, 201, 160, 160, 0, 226, 2, 206, 149, 2, 115,
];

function at(indices: number[], n: number, pattern = 'bwbwbwww', playerColors = colors) {
    let s = createGame({ boardSize: 4, playerColors }, [...pattern] as ArrowColor[]);
    for (const j of indices.slice(0, n)) s = applyMove(s, legalMoves(s)[j]);
    return s;
}

function ordered(s: FinityGameState, ply = 0, danger = false) {
    const e = evaluatePosition(s);
    const legal = order(e, legalMoves(s));
    if (danger) e.seats[(s.turnIndex + 1) % 4].finishRings = 1;
    const guide = new ResponseGuide(s, defaultModel(), {});
    const ranked = guide.order(e, legal, ply);
    expect(ranked).toHaveLength(legal.length);
    const moves = new Set(ranked.map(q => q.move));
    expect(moves.size).toBe(legal.length);
    expect(legal.every(q => moves.has(q.move))).toBe(true);
    return { first: ranked[0].move, advice: guide.report(ranked[0].move), skip: guide.skipStationPrior };
}

describe('Four-player response', () => {
    it('pins the action head to the exact parent that supplied the graph features', () => {
        const bytes = readFileSync(new URL('../src/graph/checkpoint.json', import.meta.url));
        expect(createHash('sha256').update(bytes).digest('hex')).toBe(opening.parent);
        expect(Object.keys(opening.weights).sort()).toEqual(['action.bias', 'action.weight', 'policy.weight']);
    });

    it('uses the original seat order and keeps settled or shifted positions on the general model', () => {
        const swap: PlayerColor[] = ['purple', 'red', 'yellow', 'cyan'];
        for (let i = 0; i < 4; i++) {
            const s = at(purple, i, 'bwbwbwww', swap);
            expect(shouldRespond(s)).toBe(i % 2 === 1);
            expect(shouldRespond({ ...s, winners: ['yellow'] })).toBe(false);
            expect(shouldRespond({ ...s, defaulted: ['red'] })).toBe(false);
        }
        expect(shouldRespond({ ...at(yellow, 1), turnIndex: 3 })).toBe(false);
    });

    for (const [seat, line] of [[1, yellow], [3, purple]] as const) {
        it(`recognizes the outside transfer and follow-up in seat ${seat + 1} without pruning other moves`, () => {
            const stages = ['open', 'open', 'open', 'open', 'open', 'pair', 'grow'];
            for (let i = 0; i < stages.length; i++) {
                const ply = seat + i * 4, s = at(line, ply);
                const { first, advice, skip } = ordered(s);
                expect(advice).toMatchObject({ idea: stages[i], boost: 8, source: opening.name });
                expect(skip).toBe(true);
                expect(first).toEqual(legalMoves(s)[line[ply]]);
            }
        });
    }

    it('does not promote a scripted continuation on a new root, a live threat or a simulated turn', () => {
        const s = at(yellow, 1);
        expect(ordered(s, 1)).toMatchObject({ advice: undefined, skip: false });
        expect(ordered(s, 0, true)).toMatchObject({ advice: undefined, skip: false });
        expect(shouldRespond(at(yellow, 1, 'bbwwbbww'))).toBe(false);
        const other = at([], 0);
        const move = legalMoves(other).find(({ pieceToAdd: x }) => x?.type === 'arrow' && x.toStation !== 'N')!;
        expect(ordered(applyMove(other, move)).advice).toBeUndefined();
    });

    it('proposes a return, transfer and cut when the opening was interrupted', () => {
        for (const [n, idea] of [[25, 'pivot-out'], [29, 'pivot-home'], [33, 'reach'], [37, 'seize'], [41, 'dislodge']] as const) {
            const state = at(recovery, n, 'bwwbwwww');
            const frozen = structuredClone(state);
            const { first, advice, skip } = ordered(state);
            expect(advice).toMatchObject({ idea, source: n < 33 ? 'pivot' : 'bridge', boost: 5.5, endorsedBy: opening.name });
            expect(first).toEqual(legalMoves(state)[recovery[n]]);
            expect(skip).toBe(false);
            expect(state).toEqual(frozen);
        }
    });

    it('preserves G1 for both responding seats when the first indicators match', () => {
        for (const n of [1, 3]) {
            const s = at(purple, n, 'bbwwbbww');
            expect(shouldRespond(s)).toBe(false);
            const opts = { iterations: 32, seed: 42 };
            const actual = hardSearch(s, opts);
            const baseline = hardSearch(s, { ...opts, model: defaultModel() });
            expect(actual.response).toBeUndefined();
            expect(inspectPosition(s)).toMatchObject({ model: defaultModel().name, responder: false });
            expect(actual).toEqual({ ...baseline, stats: { ...baseline.stats, elapsedMs: actual.stats.elapsedMs } });
        }
    });

    it('leaves the original ordering when the policy disagrees with an available bridge', () => {
        const route = [
            104, 194, 200, 248, 151, 0, 212, 0, 0, 132, 323, 223, 309, 165, 0, 212, 0, 0, 0,
            282, 1, 1, 0, 0, 0, 0, 0, 0, 209, 147, 0, 1, 0,
        ];
        const s = at(route, route.length, 'bwwbbwbb');
        const e = evaluatePosition(s), legal = order(e, legalMoves(s));
        const rule = returningBridge(e, legal);
        expect(rule?.idea).toBe('reach');
        const guide = new ResponseGuide(s, defaultModel(), {});
        const ranked = guide.order(e, legal, 0);
        expect(guide.stats.policies).toBe(2);
        expect(ranked[0].move).not.toEqual(rule?.move);
        expect(guide.report(ranked[0].move)).toBeUndefined();
        expect(guide.openingExploration).toBeUndefined();
    });

    it('stops suggesting a failed approach after two recent attempts', () => {
        const state = at(recovery, 33, 'bwwbwwww');
        const e = evaluatePosition(state), legal = order(e, legalMoves(state));
        const attempt = returningBridge(e, legal)!;
        expect(attempt.idea).toBe('reach');
        // Vary only the attempt counter. Each earlier occurrence is on this actor’s turn.
        const copy = structuredClone(state);
        for (const i of [29, 25]) copy.moveHistory[i].move = attempt.move;
        expect(returningBridge(evaluatePosition(copy), legal)?.move).not.toEqual(attempt.move);
    });

    it('can reject advice, preserves caller options and reports the active graph to the inspector', () => {
        const s = at([104, 184, 194], 3, 'bwwbbwbb');
        const options = Object.freeze({ iterations: 720, seed: 42 });
        const guide = new ResponseGuide(s, defaultModel(), {});
        expect(guide.openingExploration).toBe(2.4);
        const r = hardSearch(s, options);
        expect(r.response).toMatchObject({ taken: false, idea: 'open' });
        expect(legalMoves(s)).toContainEqual(r.response?.move);
        expect(r.move).not.toEqual(r.response?.move);
        expect(inspectPosition(s)).toMatchObject({ model: r.stats.graph?.model, responder: true });
        expect(inspectPosition(at(yellow, 2)).responder).toBe(false);
        expect(structuredClone(r)).toEqual(r);
    }, 15000);

    it('takes a real Purple finish before scoring and switches back for later places', () => {
        const s = at(probe.indices, -1, probe.pattern);
        expect(s.turnIndex).toBe(3);
        expect(shouldRespond(s)).toBe(true);
        const r = hardSearch(s, { iterations: 0 });
        expect(r.stats.stop).toBe('win');
        expect(r.stats.graph?.evaluations).toBe(0);
        expect(r.response).toBeUndefined();
        const after = applyMove(s, r.move);
        expect(after.winners).toEqual(['purple']);
        const next = applyMove(after, legalMoves(after)[0]);
        expect(next.turnIndex).toBe(1);
        expect(shouldRespond(next)).toBe(false);
        expect(inspectPosition(next).responder).toBe(false);
        expect(hardSearch(next, { iterations: 4 }).stats.graph?.model).toBe(defaultModel().name);
    });

    it('isolates explicit models, honors zero policy mix, deadline and abort', () => {
        const s = at(yellow, 1);
        const explicit = hardSearch(s, { iterations: 4, model: defaultModel() });
        expect(explicit.stats.graph?.model).toBe(defaultModel().name);
        expect(explicit.response).toBeUndefined();
        const plain = hardSearch(s, { iterations: 4, policyMix: 0 });
        expect(plain.response).toBeUndefined();
        expect(plain.stats.graph?.policies).toBe(0);
        const limited = hardSearch(s, { timeMs: 0 });
        expect(limited.response).toBeUndefined();
        expect(legalMoves(s)).toContainEqual(limited.move);
        const ctrl = new AbortController();
        ctrl.abort(new Error('interrupted'));
        expect(() => hardSearch(s, { signal: ctrl.signal })).toThrow('interrupted');
    });
});
