import { describe, expect, it } from 'vitest';
import { FinityEnv, mulberry32 } from './finity-env';

/** Play episodes with a random learner; returns the terminal step of each finished episode. */
async function finals(opponent: 'random' | 'easy', drawReward: number | undefined, count: number) {
    const env = new FinityEnv({ opponents: [{ kind: opponent }], seed: 5, ...(drawReward !== undefined ? { drawReward } : {}) });
    const rng = mulberry32(17);
    const out: Array<{ outcome: string | null; reward: number }> = [];
    for (let e = 0; e < count; e++) {
        let legal = (await env.reset({ seed: 200 + e })).legal;
        for (;;) {
            const step = await env.step(legal[Math.floor(rng() * legal.length)]);
            if (step.terminated) { out.push({ outcome: step.info.outcome, reward: step.reward }); break; }
            if (step.truncated) break;
            legal = step.legal;
        }
    }
    return out;
}

describe('drawReward', () => {
    it('leaves a drawn game at 0 by default', async () => {
        const draws = (await finals('random', undefined, 3)).filter((f) => f.outcome === 'draw');
        expect(draws.length).toBeGreaterThan(0);                 // random against random always ends in a forced draw
        for (const d of draws) expect(d.reward).toBe(0);
    }, 60_000);

    it('scores a drawn game as set, -1 here, like a loss', async () => {
        const draws = (await finals('random', -1, 3)).filter((f) => f.outcome === 'draw');
        expect(draws.length).toBeGreaterThan(0);
        for (const d of draws) expect(d.reward).toBe(-1);
    }, 60_000);

    it('does not change wins and losses', async () => {
        const losses = (await finals('easy', -0.5, 3)).filter((f) => f.outcome === 'loss');
        expect(losses.length).toBeGreaterThan(0);                // Easy beats a random learner
        for (const l of losses) expect(l.reward).toBe(-1);
    }, 60_000);

    it('refuses a value outside -1 to 1', () => {
        expect(() => new FinityEnv({ drawReward: 2 })).toThrow(/from -1 to 1/);
        expect(() => new FinityEnv({ drawReward: Number.NaN })).toThrow(/from -1 to 1/);
    });
});
