import { describe, expect, it } from 'vitest';
import { createBuiltinAgent, type PlayerAgent } from '@finity/agents';
import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { legalMoves } from '@finity/engine';
import { EpisodeFinishedError, FinityEnv, IllegalActionError, mulberry32, type OpponentKind, type Transition } from './finity-env';

/** Play an episode with a seeded random masked policy; returns what was seen. */
async function rollout(env: FinityEnv, seed: number, opts: { seat?: PlayerColor; opponent?: OpponentKind }, maxSteps = 400) {
    const rng = mulberry32(seed + 1000);
    const first = await env.reset({ seed, ...opts });
    const hashes: string[] = [env.currentState.zobristHash];
    const rewards: number[] = [];
    let legal = first.legal;
    let last: Transition | null = null;
    for (let i = 0; i < maxSteps && legal.length > 0; i++) {
        last = await env.step(legal[Math.floor(rng() * legal.length)]);
        hashes.push(env.currentState.zobristHash);
        rewards.push(last.reward);
        legal = last.legal;
        if (last.terminated || last.truncated) break;
    }
    return { first, last: last!, hashes, rewards };
}

describe('reset', () => {
    it('returns a full observation, a non-empty legal set inside the action range, and who moves first', async () => {
        const env = new FinityEnv();
        for (const seat of ['cyan', 'yellow'] as const) {
            const r = await env.reset({ seed: 4, seat, opponent: 'random' });
            expect(r.obs).toHaveLength(env.obsDim);
            expect(r.legal.length).toBeGreaterThan(0);
            expect(r.legal.every((a) => a >= 0 && a < env.actionCount)).toBe(true);
            // yellow moves second, so the opponent has already opened
            expect(r.info.plies).toBe(seat === 'yellow' ? 1 : 0);
            expect(env.seat).toBe(seat);
        }
    });

    it('draws both seats when none is given, and the draw is a function of the seed', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'random' }] });
        const seats = new Set<string>();
        for (let seed = 0; seed < 24; seed++) {
            const a = await env.reset({ seed });
            const b = await env.reset({ seed });
            expect(b.info.seat).toBe(a.info.seat);
            seats.add(a.info.seat);
        }
        expect([...seats].sort()).toEqual(['cyan', 'yellow']);
    });
});

describe('determinism', () => {
    it('replays the same game from the same seed on the same env and on a fresh one (Easy)', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'easy' }] });
        const a = await rollout(env, 21, {});
        const b = await rollout(env, 21, {});
        const c = await rollout(new FinityEnv({ opponents: [{ kind: 'easy' }] }), 21, {});
        expect(b.hashes).toEqual(a.hashes);
        expect(c.hashes).toEqual(a.hashes);
        expect(c.rewards).toEqual(a.rewards);
    }, 60_000);

    it('is deterministic against Medium too, so its time budget does not leak into training', async () => {
        const mk = () => new FinityEnv({ opponents: [{ kind: 'medium' }], maxMoves: 30 });
        const a = await rollout(mk(), 8, { seat: 'cyan' });
        const b = await rollout(mk(), 8, { seat: 'cyan' });
        expect(b.hashes).toEqual(a.hashes);
    }, 120_000);
});

describe('step contract', () => {
    it('throws on an illegal action and keeps the episode usable', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'random' }] });
        const r = await env.reset({ seed: 2, seat: 'cyan' });
        const illegal = [...Array(env.actionCount).keys()].find((i) => !r.legal.includes(i))!;
        await expect(env.step(illegal)).rejects.toThrow(IllegalActionError);
        await expect(env.step(-1)).rejects.toThrow(IllegalActionError);
        const t = await env.step(r.legal[0]); // the failed calls changed nothing
        expect(t.info.plies).toBe(2);
    });

    it('refuses to step a finished episode', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'random' }] });
        const { last } = await rollout(env, 6, { seat: 'cyan' });
        expect(last.terminated || last.truncated).toBe(true);
        expect(last.legal).toEqual([]);
        await expect(env.step(0)).rejects.toThrow(EpisodeFinishedError);
    });

    it('scores a forced draw as 0 and terminated, not truncated (random vs random)', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'random' }] });
        const { last, rewards } = await rollout(env, 9, { seat: 'cyan' });
        expect(last.terminated).toBe(true);
        expect(last.truncated).toBe(false);
        expect(last.info.endReason).toBe('forced_draw');
        expect(last.info.outcome).toBe('draw');
        expect(rewards.every((r) => r === 0)).toBe(true);
    });

    it('scores a loss as -1 and pays it at the step that ends the game (random learner vs Easy)', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'easy' }] });
        const { last, rewards } = await rollout(env, 3, { seat: 'cyan' });
        expect(last.info.outcome).toBe('loss');
        expect(last.reward).toBe(-1);
        expect(rewards.slice(0, -1).every((r) => r === 0)).toBe(true);
    }, 60_000);

    it('scores a win as +1 (an Easy agent playing the learner seat beats a random opponent)', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'random' }] });
        let wins = 0;
        for (let seed = 1; seed <= 4 && wins === 0; seed++) {
            const r = await env.reset({ seed, seat: 'cyan' });
            const brain = createBuiltinAgent('easy', 2, seed);
            const ac = new AbortController();
            let t: Transition | null = null;
            let legal = r.legal;
            while (legal.length > 0) {
                const move = await brain.move('cyan', structuredClone(env.currentState) as FinityGameState, { signal: ac.signal, moveIndex: 0 });
                t = await env.step(env.actionIndexOf(move));
                legal = t.legal;
                if (t.terminated || t.truncated) break;
            }
            if (t?.info.outcome === 'win') {
                wins++;
                expect(t.reward).toBe(1);
                expect(t.terminated).toBe(true);
            }
        }
        expect(wins).toBeGreaterThan(0);
    }, 120_000);

    it('marks the move cap as truncated with a zero base reward', async () => {
        const env = new FinityEnv({ opponents: [{ kind: 'weighted' }], maxMoves: 10 });
        const { last } = await rollout(env, 5, { seat: 'cyan' });
        expect(last.truncated).toBe(true);
        expect(last.terminated).toBe(false);
        expect(last.info.endReason).toBe('move_cap');
        expect(last.info.plies).toBe(10);
        expect(last.reward).toBe(0);
        expect(last.legal).toEqual([]);
    });

    it('adds the shaping hook to the reward and nothing else', async () => {
        const seen: Array<[number, number]> = [];
        const env = new FinityEnv({
            opponents: [{ kind: 'random' }],
            shaping: (prev, next) => {
                seen.push([prev.moveHistory.length, next.moveHistory.length]);
                return 0.25;
            },
        });
        const { rewards } = await rollout(env, 12, { seat: 'cyan' });
        expect(rewards.every((r) => r === 0.25)).toBe(true); // random vs random: draw, so base reward is 0 throughout
        expect(seen[0]).toEqual([0, 2]); // learner moved at ply 0, opponent replied, learner decides at ply 2
    });
});

describe('opponent handling', () => {
    /** Always returns a move that cannot be legal. */
    const cheater: PlayerAgent = {
        id: 'cheater', label: 'cheater', description: '', author: 'test', type: 'scripted',
        async move() {
            return { type: 'remove', pieceToRemove: { type: 'blocker', color: 'cyan', slotId: 0 } } as MoveAction;
        },
    };

    it('fails loudly if an opponent plays an illegal move', async () => {
        const env = new FinityEnv({ opponentFactory: () => cheater });
        await expect(env.reset({ seed: 1, seat: 'yellow' })).rejects.toThrow(/illegal move/);
    });

    it('hands agents a clone, so a misbehaving agent cannot corrupt the game', async () => {
        const vandal: PlayerAgent = {
            ...cheater, id: 'vandal',
            async move(color, state) {
                const move = legalMoves(state, color)[0]; // chosen before the scribbling, so it stays legal on the real board
                state.board.slots[0].contains = { type: 'blocker', color: 'cyan', slotId: 0 };
                state.board.stations['N'].basePost = null;
                return move;
            },
        };
        const env = new FinityEnv({ opponentFactory: () => vandal });
        await env.reset({ seed: 1, seat: 'yellow' });
        // the vandal scribbled on its copy; the real board still has the original blocker layout
        const real = env.currentState.board.stations['N'].basePost;
        expect(real).toBe('cyan');
    });
});
