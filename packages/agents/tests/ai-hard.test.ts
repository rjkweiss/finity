import { describe, expect, it } from 'vitest';
import {
    applyMove, computeZobristHash, createGame, legalMoves, type ArrowColor, type PlayerColor,
} from '@finity/engine';
import {
    checkForcedFinish, createBuiltinAgent, defaultModel, GraphModel, HardAgent, hardSearch, inspectPosition, mcts, minimax, MoveAbortedError,
} from '../src';
import { encode, NODE, STATIONS } from '../src/graph/features';
import { GraphGuide } from '../src/graph/guide';
import checkpoint from '../src/graph/checkpoint.json';
import { evaluatePosition } from '../src/search/evaluate';
import { order, winsNext } from '../src/search/policy';
import { utilities } from '../src/search/utility';
import probes from '../../../tools/training-runner/probes.json';

const colors: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];
const context = () => ({ signal: new AbortController().signal, moveIndex: 0 });
function game(n: 2 | 3 | 4, ply = 0) {
    const { pattern, indices } = probes[n - 2];
    let s = createGame({ boardSize: n, playerColors: colors.slice(0, n) }, [...pattern] as ArrowColor[]);
    for (const j of indices.slice(0, ply)) s = applyMove(s, legalMoves(s)[j]);
    return s;
}

describe('Graph inference', () => {
    it('rejects incompatible or non-finite weights before search', () => {
        expect(() => new GraphModel({ ...checkpoint, version: -1 })).toThrow(/Incompatible/);
        expect(() => new GraphModel({ ...checkpoint, scale: [NaN] })).toThrow(/Invalid/);
        expect(() => new GraphModel({ ...checkpoint, weights: {} })).toThrow(/Invalid/);
        expect(() => new GraphModel({
            ...checkpoint, weights: {
                ...checkpoint.weights,
                'value.weight': checkpoint.weights['value.weight'].map(() => NaN)
            }
        })).toThrow(/Invalid/);
    });

    for (const n of [2, 3, 4] as const) {
        it(`represents ${n}P stations and all legal choices without admitting a second copy of a move`, () => {
            const s = game(n, 17);
            const moves = legalMoves(s);
            const e = evaluatePosition(s), g = encode(e);
            expect(g.nodes.length).toBe(n * STATIONS * NODE);
            const present = g.nodes.filter((v, i) => i % NODE === 0 && v === 1);
            expect(present.length).toBe(n * Object.keys(s.board.stations).length);
            const choices = order(e, moves), model = defaultModel();
            const z = model.forward(e);
            expect(z.values).toHaveLength(n);
            expect(z.values.every(Number.isFinite)).toBe(true);
            const logits = model.score(e, choices, z);
            expect(logits).toHaveLength(moves.length);
            expect(logits.every(Number.isFinite)).toBe(true);
            expect(Math.max(...logits)).toBeGreaterThan(Math.min(...logits));
            const reranked = new GraphGuide(model, {}).order(e, choices, 0);
            expect(reranked).toHaveLength(moves.length);
            expect(new Set(reranked.map(c => c.move))).toEqual(new Set(moves));
        });

        it(`preserves the ${n}P position value under a simultaneous color exchange`, () => {
            const s = game(n, 12), other = structuredClone(s);
            const flip = (c: ArrowColor): ArrowColor => c === 'b' ? 'w' : 'b';
            other.pathPattern = other.pathPattern.map(flip);
            for (const slot of other.board.slots) {
                if (slot.contains?.type === 'arrow') slot.contains.color = flip(slot.contains.color);
            }
            other.zobristHash = computeZobristHash(other);
            const score = (t: typeof s) => defaultModel().forward(evaluatePosition(t)).values;
            const original = score(s);
            score(other).forEach((x, i) => expect(x).toBeCloseTo(original[i], 5));
        });
    }

    it('masks retired seats and never reuses a value across draw clocks', () => {
        const s = game(4, 16);
        s.defaulted = ['purple'];
        s.winners = ['yellow'];
        const e = evaluatePosition(s);
        const guide = new GraphGuide(defaultModel(), {});
        const result = defaultModel().forward(e);
        expect(result.values[1]).toBe(-Infinity);
        expect(result.values[3]).toBe(-Infinity);
        expect(result.values[0]).toBeGreaterThan(-Infinity);
        const score = utilities(s, s, () => e, guide);
        expect(score[1]).toBe(0);
        expect(score[3]).toBe(0);
        expect(score[0] + score[2]).toBeCloseTo(1);
        expect(guide.stats.evaluations).toBe(1);
        guide.strength(evaluatePosition({ ...s, turnsSinceRingChange: s.turnsSinceRingChange + 1 }), 0, 0);
        expect(guide.stats.evaluations).toBe(2);
        expect(hardSearch(s, { iterations: 8 }).algorithm).toBe('mcts');
    });
});

describe('Hard AI', () => {
    for (const n of [2, 3, 4] as const) {
        it(`plays at ${n} seats with graph value and policy calls and a legal line`, () => {
            const agent = createBuiltinAgent('hard', n);
            expect(agent).toBeInstanceOf(HardAgent);
            expect(agent).toMatchObject({ id: 'ai-hard', label: 'Hard AI' });
            const state = game(n, 12);
            const before = structuredClone(state);
            const opts = { maxNodes: 56, iterations: 16, seed: 42 };
            const r = hardSearch(state, opts);
            expect(r.algorithm).toBe(n === 2 ? 'minimax' : 'mcts');
            expect(r.stats.graph?.model).toBe(defaultModel().name);
            expect(r.stats.graph?.evaluations).toBeGreaterThan(1);
            expect(r.stats.graph?.policies).toBeGreaterThanOrEqual(1);
            expect(r.stats.graph?.candidates).toBeGreaterThanOrEqual(legalMoves(state).length);
            expect(r.move).toEqual(r.line[0]);
            expect(hardSearch(state, opts).move).toEqual(r.move);
            let s = state;
            for (const m of r.line) {
                expect(legalMoves(s)).toContainEqual(m);
                s = applyMove(s, m);
            }
            expect(Number.isFinite(r.score)).toBe(true);
            expect(state).toEqual(before);
        });

        it(`takes a real ${n}P win before network ranking and handles a zero-time fallback`, () => {
            const s = game(n, -1);
            const r = hardSearch(s, { maxNodes: 0, iterations: 0 });
            expect(r.stats.stop).toBe('win');
            expect(winsNext(s, applyMove(s, r.move))).toBe(true);
            expect(r.stats.graph?.evaluations).toBe(0);
            expect(legalMoves(s)).toContainEqual(hardSearch(s, { timeMs: 0 }).move);
        });
    }

    it('can isolate the two search enhancements from the learned contribution', () => {
        const state = game(2, 6);
        const options = { width: 5, rootWidth: 6, maxDepth: 4, pvs: true, reductions: true };
        const plain = minimax(state, options);
        const isolated = hardSearch(state, { ...options, valueMix: 0, policyMix: 0 });
        expect(isolated.stats.graph).toMatchObject({ evaluations: 0, policies: 0 });
        expect(isolated.stats.reductions?.probes).toBeGreaterThan(0);
        expect(isolated.stats.pvs?.probes).toBeGreaterThan(0);
        expect(isolated.score).toBe(plain.score);
        expect(isolated.line).toEqual(plain.line);
        expect(isolated.alternatives).toEqual(plain.alternatives);
    }, 15000);

    it('keeps a checked defense when the prior leader is refuted during depth two', () => {
        // Position before move 39 of a development duel. No move is hardcoded in the search.
        let s = createGame({ boardSize: 2, playerColors: colors.slice(0, 2) }, [...'wwbwwwwb'] as ArrowColor[]);
        for (const i of [105, 175, 198, 193, 0, 0, 0, 0, 201, 0, 0, 75, 198, 0, 65, 0, 113, 0, 1,
            0, 0, 0, 1, 165, 199, 132, 60, 186, 0, 76, 95, 137, 155, 0, 153, 128, 150, 145]) {
            s = applyMove(s, legalMoves(s)[i]);
        }
        const old = hardSearch(s, { maxNodes: 600, rescueLoss: false });
        expect(old.move.pieceToAdd).toMatchObject({ type: 'arrow', color: 'b', slotId: 19 });
        const partial = hardSearch(s, { maxNodes: 100 });
        expect(partial.rescue).toBeUndefined();
        expect(partial.move).toEqual(old.move);
        const r = hardSearch(s, { maxNodes: 600 });
        expect(r.stats).toMatchObject({ stop: 'nodes', nodes: 600, depth: 1 });
        expect(r.rescue).toMatchObject({ original: old.move, replies: 157 });
        expect(r.move.pieceToAdd).toMatchObject({ type: 'arrow', color: 'w', slotId: 45 });
        expect(r.line[0]).toEqual(r.move);
        expect(r.alternatives).toEqual([]);
        const child = applyMove(s, old.move);
        const attack = legalMoves(child).findIndex(m => JSON.stringify(m) === JSON.stringify(r.rescue!.attack));
        expect(checkForcedFinish(child, attack)).toMatchObject({ status: 'forced', repliesChecked: 157 });
        const complete = hardSearch(s, { maxNodes: 2600 });
        expect(complete.stats.depth).toBeGreaterThanOrEqual(2);
        expect(complete.move).toEqual(r.move);
        expect(complete.rescue).toBeUndefined();
    }, 20000);

    it('spends the default duel budget on selective search guided by the shared model', () => {
        const state = game(2, 6);
        const result = hardSearch(state, { maxNodes: 600 });
        expect(result.stats.graph?.policies).toBeGreaterThan(1);
        expect(result.stats.reductions?.probes).toBeGreaterThan(0);
        expect(result.stats.pvs?.probes).toBeGreaterThan(0);
    }, 15000);

    it.each([
        { pattern: 'wwbwwwwb', history: [105, 185, 195, 243, 0], station: 'N' },
        { pattern: 'wwwwbbww', history: [105, 185, 195, 243, 0, 337, 0], station: 'S' },
    ])('can take the lower ring at a contested $station without changing Medium', ({ pattern, history, station }) => {
        let s = createGame({ boardSize: 4, playerColors: colors }, [...pattern] as ArrowColor[]);
        for (const index of history) s = applyMove(s, legalMoves(s)[index]);
        const options = { iterations: 80, seed: 42 };
        const chosen = hardSearch(s, options);
        expect(chosen.move).toMatchObject({ type: 'place', station, pieceToAdd: { type: 'ring', size: 'm' } });
        expect(hardSearch(s, { ...options, contestedReply: 'cut' }).move.pieceToRemove?.type).toBe('arrow');
        expect(mcts(s, options).move.pieceToRemove?.type).toBe('arrow');
    }, 15000);

    it.each([{ ply: 13, hub: 'N' }, { ply: 15, hub: 'S' }])(
        'checks a medium ring at $hub even when paired access ranks outside the opening shortlist', ({ ply, hub }) => {
            let s = createGame({ boardSize: 4, playerColors: colors }, [...'bbbwwbbb'] as ArrowColor[]);
            const history = [104, 184, 194, 242, 145, 0, 206, 0, 325, 161, 311, 213, 0, 156, 0];
            for (const j of history.slice(0, ply)) s = applyMove(s, legalMoves(s)[j]);
            const guide = new GraphGuide(defaultModel(), {});
            const e = evaluatePosition(s);
            const ranked = guide.order(e, order(e), 0);
            const options = { iterations: 48, seed: 42 };
            const r = hardSearch(s, options);
            expect(r.move).toMatchObject({ type: 'place', station: hub, pieceToAdd: { type: 'ring', size: 'm' } });
            const rank = ranked.findIndex(c => JSON.stringify(c.move) === JSON.stringify(r.move));
            expect(rank).toBeGreaterThanOrEqual(20);
            expect(r.stats.rootMovesVisited).toBeGreaterThan(1);
            expect(hardSearch(s, { ...options, recontestPair: false }).move).not.toEqual(r.move);
            const raw = hardSearch(s, { ...options, openingStations: false });
            expect(hardSearch(s, { ...options, openingStations: false, recontestPair: false }).move).toEqual(raw.move);
            expect(mcts(s, options).move).toEqual(mcts(s, { ...options, recontestPair: false }).move);
        }, 15000,
    );

    it('can lower the prior of a third quiet reversal without rejecting it', () => {
        let s = createGame({ boardSize: 4, playerColors: colors }, [...'bbbwbbww'] as ArrowColor[]);
        for (const j of [
            104, 184, 194, 242, 0, 337, 0, 339, 246, 0, 177, 195, 220, 133, 0, 206, 248, 0,
            0, 265, 1, 125, 171, 1, 1, 0, 255, 1, 255, 254, 255, 65, 253, 186, 248, 224,
        ]) s = applyMove(s, legalMoves(s)[j]);
        const legal = legalMoves(s);
        const e = evaluatePosition(s);
        const c = order(e, legal).find(x => x.move === legal[240])!;
        expect(c.move).toMatchObject({ type: 'replace', pieceToAdd: { slotId: 10 } });
        const next = evaluatePosition(applyMove(s, c.move));
        const guide = new GraphGuide(defaultModel(), { retryCost: 1.5 });
        expect(guide.retry(e, next, c)).toBe(1.5);
        expect(guide.retry(evaluatePosition({ ...s, moveHistory: [] }), next, c)).toBe(0);
        expect(new GraphGuide(defaultModel(), { retryCost: 0 }).retry(e, next, c)).toBe(0);
        expect(guide.order(e, order(e, legal), 0).some(x => x.move === c.move)).toBe(true);
    });

    it('honors the orchestrator abort, turn and invalid position contracts', async () => {
        const agent = new HardAgent({ maxNodes: 8 });
        const s = game(2);
        await expect(agent.move('yellow', s, context())).rejects.toThrow('Wrong seat');
        await expect(agent.move('cyan', s, { ...context(), signal: AbortSignal.abort('reset') }))
            .rejects.toBeInstanceOf(MoveAbortedError);
        expect(legalMoves(s)).toContainEqual(await agent.move('cyan', s, context()));
        expect(() => hardSearch(s, { valueMix: 1.5 })).toThrow(RangeError);
        expect(() => hardSearch(game(2, 100))).toThrow(/live Finity turn/);
    });
});

describe('Read-only inspector', () => {
    for (const n of [2, 3, 4] as const) {
        it(`compares legal moves on a copyable ${n}P position`, () => {
            const state = game(n, 12);
            const before = structuredClone(state);
            const read = inspectPosition(state);
            const actions = legalMoves(state);
            expect(read.legal).toBe(actions.length);
            expect(read.actor).toBe(colors[state.turnIndex]);
            expect(read.comparison).toBeUndefined();
            expect(read.seats.reduce((sum, s) => sum + s.share, 0)).toBeCloseTo(1);
            expect(read.suggestions).toHaveLength(3);
            read.suggestions.forEach(move => expect(actions).toContainEqual(move));
            const compared = inspectPosition(state, true, 0);
            expect(structuredClone(compared)).toEqual(compared);
            for (const answer of Object.values(compared.comparison!)) {
                expect(answer.algorithm).toBe(n === 2 ? 'minimax' : 'mcts');
                expect(answer.graphRank).toBeGreaterThan(0);
                expect(answer.graphRank).toBeLessThanOrEqual(actions.length);
                expect(actions).toContainEqual(answer.move);
            }
            expect(state).toEqual(before);
        });
    }
    for (const n of [3, 4] as const) {
        it(`keeps multiplayer search after an actual finish on a ${n}P board`, () => {
            const state = game(n, probes[n - 2].indices.length);
            expect(state.winners).toHaveLength(1);
            const r = hardSearch(state, { iterations: 16 });
            expect(r.algorithm).toBe('mcts');
            expect(legalMoves(state)).toContainEqual(r.move);
            const read = inspectPosition(state);
            expect(read.seats.find(p => p.color === state.winners[0])).toMatchObject({ active: false, share: 0 });
            expect(read.seats.reduce((sum, p) => sum + p.share, 0)).toBeCloseTo(1);
        });
    }
    it('declines a completed game', () => {
        expect(() => inspectPosition(game(2, probes[0].indices.length))).toThrow(/before the game ended/);
    });
});
