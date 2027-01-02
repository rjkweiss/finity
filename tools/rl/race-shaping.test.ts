import { describe, expect, it } from 'vitest';
import { applyMove, createGame, generatePathPattern, legalMoves, type ArrowColor } from '@finity/engine';
import type { FinityGameState, PlayerColor } from '@finity/engine';
import { createBuiltinAgent } from '@finity/agents';
import probes from '../training-runner/probes.json';
import { FinityEnv, mulberry32 } from './finity-env';
import { RACE_WEIGHTS, createShaping, potentialShaping, racePotential } from './race-shaping';

const W = { race: RACE_WEIGHTS.race, urgency: RACE_WEIGHTS.urgency, objective: RACE_WEIGHTS.objective };
const opening = (seed: number): FinityGameState =>
    createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, generatePathPattern(mulberry32(seed)));

/** Every position of one Easy-vs-Easy game, first to last. */
async function gamePositions(seed: number): Promise<FinityGameState[]> {
    let s = opening(seed);
    const agents = { cyan: createBuiltinAgent('easy', 2, seed), yellow: createBuiltinAgent('easy', 2, seed + 50) };
    const ac = new AbortController();
    const out = [s];
    while (s.playStatus === 'playing' && s.moveHistory.length < 300) {
        const c = s.config.playerColors[s.turnIndex] as 'cyan' | 'yellow';
        s = applyMove(s, await agents[c].move(c, structuredClone(s), { signal: ac.signal, moveIndex: s.moveHistory.length }));
        out.push(s);
    }
    return out;
}

describe('racePotential', () => {
    it('is exactly 0 at the opening for both seats, for the symmetric variants, over many patterns', () => {
        for (let seed = 1; seed <= 25; seed++) {
            const s = opening(seed);
            for (const me of ['cyan', 'yellow'] as const) {
                expect(Math.abs(racePotential(s, me, 'full', 100, W))).toBeLessThan(1e-9);
                expect(Math.abs(racePotential(s, me, 'race-urgency', 100, W))).toBeLessThan(1e-9);
            }
        }
    });

    it('is within 0.2 of 0 at the opening for the own-progress variant (centred on the usual opening distances)', () => {
        for (let seed = 1; seed <= 25; seed++) {
            expect(Math.abs(racePotential(opening(seed), 'cyan', 'own', 100, W))).toBeLessThan(0.2);
        }
    });

    it('is the negative of the opponent\'s view for the symmetric variants, and 0 once the game is over', async () => {
        // The current Easy-vs-Easy game can reach the harness cap still playing.
        // A recorded legal finish tests terminal shaping independently of bot changes.
        const duel = probes.find(p => p.size === 2)!;
        let state = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, [...duel.pattern] as ArrowColor[]);
        const positions = [state];
        for (const i of duel.indices) {
            state = applyMove(state, legalMoves(state)[i]);
            positions.push(state);
        }
        let nonZero = 0;
        for (const s of positions) {
            for (const variant of ['full', 'race-urgency'] as const) {
                const a = racePotential(s, 'cyan', variant, 100, W);
                const b = racePotential(s, 'yellow', variant, 100, W);
                expect(Math.abs(a + b)).toBeLessThan(1e-9);
                if (Math.abs(a) > 1e-9) nonZero++;
            }
        }
        expect(nonZero).toBeGreaterThan(10);                              // it actually moves during a game
        const last = positions[positions.length - 1];
        expect(last.playStatus).toBe('over');
        expect(racePotential(last, 'cyan', 'full', 100, W)).toBe(0);
    }, 60_000);

    it('rises when the learner shortens its own route (own variant)', async () => {
        const positions = await gamePositions(4);
        const values = positions.filter((s) => s.playStatus === 'playing').map((s) => racePotential(s, 'cyan', 'own', 100, W));
        expect(Math.max(...values)).toBeGreaterThan(values[0] + 0.3);
    }, 60_000);
});

describe('potentialShaping', () => {
    it('computes each position once: three calls for two steps, not four', () => {
        let calls = 0;
        const hook = potentialShaping(() => ++calls, 0.9);
        const [s0, s1, s2] = [{}, {}, {}] as FinityGameState[];
        hook(s0, s1, 'cyan');
        hook(s1, s2, 'cyan');
        expect(calls).toBe(3);
    });

    it('is gamma * phi(next) - phi(prev)', () => {
        const values = new Map<object, number>();
        const [a, b] = [{}, {}] as FinityGameState[];
        values.set(a, 0.5);
        values.set(b, 2);
        expect(potentialShaping((s) => values.get(s)!, 0.9)(a, b, 'cyan')).toBeCloseTo(0.9 * 2 - 0.5, 12);
    });
});

describe('createShaping', () => {
    it('accepts a valid spec, with and without weight overrides', () => {
        expect(() => createShaping({ kind: 'race', variant: 'full', scale: 100, gamma: 0.99 })).not.toThrow();
        expect(() => createShaping({ kind: 'race', variant: 'own', gamma: 1, weights: { urgency: 0 } })).not.toThrow();
    });

    it('names what is wrong with a bad spec', () => {
        expect(() => createShaping(null)).toThrow(/object/);
        expect(() => createShaping({ kind: 'other', variant: 'full', gamma: 0.9 })).toThrow(/unknown shaping kind/);
        expect(() => createShaping({ kind: 'race', variant: 'nope', gamma: 0.9 })).toThrow(/unknown shaping variant/);
        expect(() => createShaping({ kind: 'race', variant: 'full', gamma: 1.5 })).toThrow(/gamma/);
        expect(() => createShaping({ kind: 'race', variant: 'full', gamma: 0.9, scale: 0 })).toThrow(/scale/);
        expect(() => createShaping({ kind: 'race', variant: 'full', gamma: 0.9, weights: { tempo: 4 } })).toThrow(/unknown shaping weight/);
    });
});

describe('inside the environment', () => {
    /** Random learner against Easy; returns per-episode records. */
    async function episodes(gamma: number, variant: 'full' | 'own', count: number, shaped = true) {
        const env = new FinityEnv({
            opponents: [{ kind: 'easy' }],
            seed: 7,
            ...(shaped ? { shaping: createShaping({ kind: 'race', variant, scale: 100, gamma }) } : {}),
        });
        const rng = mulberry32(99);
        const out: Array<{ phi0: number; discounted: number; rewards: number[]; bonuses: number[]; terminated: boolean }> = [];
        for (let e = 0; e < count; e++) {
            const first = await env.reset({ seed: 100 + e });
            const phi0 = racePotential(env.currentState as FinityGameState, env.seat as PlayerColor, variant, 100, W);
            let legal = first.legal;
            const rewards: number[] = [];
            const bonuses: number[] = [];
            let discounted = 0, t = 0, terminated = false;
            while (legal.length > 0) {
                const step = await env.step(legal[Math.floor(rng() * legal.length)]);
                rewards.push(step.reward);
                bonuses.push(step.info.shaping);
                discounted += Math.pow(gamma, t++) * step.info.shaping;
                legal = step.legal;
                if (step.terminated || step.truncated) { terminated = step.terminated; break; }
            }
            out.push({ phi0, discounted, rewards, bonuses, terminated });
        }
        return out;
    }

    it('the bonuses telescope: over a finished game they sum to -phi(start), discounted or not', async () => {
        for (const gamma of [1, 0.9]) {
            for (const variant of ['full', 'own'] as const) {
                const eps = (await episodes(gamma, variant, 4)).filter((e) => e.terminated);
                expect(eps.length).toBeGreaterThan(0);
                for (const e of eps) expect(Math.abs(e.discounted + e.phi0)).toBeLessThan(1e-9);
            }
        }
    }, 120_000);

    it('reward is the terminal reward plus the reported bonus, and the bonus is not zero throughout', async () => {
        const eps = await episodes(0.99, 'full', 3);
        let nonZero = 0;
        for (const e of eps) {
            e.rewards.forEach((r, i) => {
                const terminal = r - e.bonuses[i];
                expect([-1, 0, 1].some((v) => Math.abs(terminal - v) < 1e-9)).toBe(true);
                if (Math.abs(e.bonuses[i]) > 1e-9) nonZero++;
            });
        }
        expect(nonZero).toBeGreaterThan(10);
    }, 120_000);

    it('without shaping every bonus is exactly 0 and the reward is the plain terminal reward', async () => {
        for (const e of await episodes(0.99, 'full', 2, false)) {
            expect(e.bonuses.every((b) => b === 0)).toBe(true);
            expect(e.rewards.every((r) => r === 0 || r === 1 || r === -1)).toBe(true);
        }
    }, 120_000);
});
