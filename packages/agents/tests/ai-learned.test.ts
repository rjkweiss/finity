import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { applyMove, createGame, generatePathPattern } from '@finity/engine';
import type { FinityGameState, PlayerColor } from '@finity/engine';
import { LearnedAgent } from '../src/ai-learned';
import { seededRng } from '../src/ai-common';
import { createBuiltinAgent } from '../src/ai-builtin';
import { MoveAbortedError, type PlayerAgent } from '../src/interface';
import { RandomAgent } from '../src/ai-random';
import { parsePolicy } from '../src/learned-policy';
import { encodeMove, legalActions, makeLayout } from '../src/rl-encoding';

const tinyJson = JSON.parse(readFileSync(new URL('./fixtures/learned-tiny.json', import.meta.url), 'utf8'));
const tiny = () => parsePolicy(JSON.parse(JSON.stringify(tinyJson)));
const layout = makeLayout(2);
const ctx = () => ({ signal: new AbortController().signal, moveIndex: 0 });

function opening(seed: number): FinityGameState {
    return createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, generatePathPattern(seededRng(seed)));
}

/** Play until the game ends or 300 plies; every move the learned agent makes is checked against the legal set. */
async function play(learned: PlayerAgent, other: PlayerAgent, learnedColor: PlayerColor, seed: number) {
    let s = opening(seed);
    const hashes: string[] = [];
    while (s.playStatus === 'playing' && s.moveHistory.length < 300) {
        const c = s.config.playerColors[s.turnIndex];
        const move = await (c === learnedColor ? learned : other).move(c, structuredClone(s), ctx());
        if (c === learnedColor) expect(legalActions(layout, s, c).byIndex.has(encodeMove(layout, s, c, move))).toBe(true);
        s = applyMove(s, move);
        hashes.push(s.zobristHash);
    }
    return { state: s, hashes };
}

describe('LearnedAgent', () => {
    it('is an ml agent with a label the UI can show', () => {
        const a = new LearnedAgent({ policy: tiny() });
        expect(a.type).toBe('ai-ml');
        expect(a.label).toBe('Hard (learned)');
    });

    it('plays a legal move from either seat', async () => {
        const a = new LearnedAgent({ policy: tiny() });
        const s0 = opening(1);
        const first = await a.move('cyan', s0, ctx());
        expect(legalActions(layout, s0, 'cyan').byIndex.has(encodeMove(layout, s0, 'cyan', first))).toBe(true);
        const s1 = applyMove(s0, first);
        const second = await a.move('yellow', s1, ctx());
        expect(legalActions(layout, s1, 'yellow').byIndex.has(encodeMove(layout, s1, 'yellow', second))).toBe(true);
    });

    it('plays whole games against Random from both seats with only legal moves, and the same game twice', async () => {
        for (const color of ['cyan', 'yellow'] as const) {
            const a = await play(new LearnedAgent({ policy: tiny() }), new RandomAgent({ rng: seededRng(5) }), color, 11);
            const b = await play(new LearnedAgent({ policy: tiny() }), new RandomAgent({ rng: seededRng(5) }), color, 11);
            expect(a.hashes.length).toBeGreaterThan(10);
            expect(a.hashes).toEqual(b.hashes);
        }
    }, 60_000);

    it('plays a game against Easy with only legal moves', async () => {
        const g = await play(new LearnedAgent({ policy: tiny() }), createBuiltinAgent('easy', 2, 3), 'cyan', 21);
        expect(g.hashes.length).toBeGreaterThan(10);
    }, 60_000);

    it('samples legal moves when given a temperature', async () => {
        const a = new LearnedAgent({ policy: tiny(), temperature: 1, rng: seededRng(9) });
        const g = await play(a, new RandomAgent({ rng: seededRng(5) }), 'cyan', 31);
        expect(g.hashes.length).toBeGreaterThan(10);
    }, 60_000);

    it('rejects with MoveAbortedError when the move is cancelled', async () => {
        const ac = new AbortController();
        ac.abort({ kind: 'timeout' });
        const a = new LearnedAgent({ policy: tiny() });
        await expect(a.move('cyan', opening(1), { signal: ac.signal, moveIndex: 0 })).rejects.toThrow(MoveAbortedError);
    });

    it('refuses a network trained on a different board encoding, and refuses 3-player games', async () => {
        const wrongVersion = tiny();
        wrongVersion.encodingVersion = 99;
        await expect(new LearnedAgent({ policy: wrongVersion }).move('cyan', opening(1), ctx())).rejects.toThrow(/different board encoding/);

        const wrongSize = tiny();
        wrongSize.obsDim = 10;
        await expect(new LearnedAgent({ policy: wrongSize }).move('cyan', opening(1), ctx())).rejects.toThrow(/different board encoding/);

        const three = createGame({ playerColors: ['cyan', 'yellow', 'red'], boardSize: 3 }, generatePathPattern(seededRng(1)));
        await expect(new LearnedAgent({ policy: tiny() }).move('cyan', three, ctx())).rejects.toThrow(/2-player/);
    });

    it('loads weights from a URL, and a failed load surfaces as a rejected move naming the URL', async () => {
        const ok = LearnedAgent.fromUrl('/models/hard-v1.json', {
            fetchFn: (async () => ({ ok: true, status: 200, json: async () => tinyJson })) as unknown as typeof fetch,
        });
        expect((await ok.move('cyan', opening(1), ctx())).type).toBeTruthy();

        const missing = LearnedAgent.fromUrl('/models/hard-v1.json', {
            fetchFn: (async () => ({ ok: false, status: 404, json: async () => ({}) })) as unknown as typeof fetch,
        });
        await expect(missing.move('cyan', opening(1), ctx())).rejects.toThrow(/hard-v1\.json: HTTP 404/);
    });
});
