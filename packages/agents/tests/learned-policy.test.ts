import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { decodeFloat32, logits, parsePolicy, pickGreedy, sampleLegal } from '../src/learned-policy';
import { ENCODING_VERSION, makeLayout } from '../src/rl-encoding';

/** A 431-16-16-448 network written by tools/rl/python/export_policy.py's packing code from numpy weights, with numpy's own answers. */
const tiny = JSON.parse(readFileSync(new URL('./fixtures/learned-tiny.json', import.meta.url), 'utf8'));
const clone = () => JSON.parse(JSON.stringify(tiny));

function base64Floats(values: number[]): string {
    const view = new DataView(new ArrayBuffer(values.length * 4));
    values.forEach((v, i) => view.setFloat32(i * 4, v, true));
    let s = '';
    for (const byte of new Uint8Array(view.buffer)) s += String.fromCharCode(byte);
    return btoa(s);
}

describe('decodeFloat32', () => {
    it('reads little-endian float32 from base64', () => {
        const values = [1, -2.5, 0.1, 3e8, 0];
        expect(Array.from(decodeFloat32(base64Floats(values)))).toEqual(values.map(Math.fround));
    });

    it('rejects data that is not whole numbers of 4 bytes', () => {
        expect(() => decodeFloat32(btoa('abc'))).toThrow(/multiple of 4/);
    });
});

describe('parsePolicy', () => {
    it('accepts the exported file and reads its sizes', () => {
        const p = parsePolicy(tiny);
        expect(p.layers.map((l) => [l.nin, l.nout])).toEqual([[431, 16], [16, 16], [16, 448]]);
        expect(p.obsDim).toBe(431);
        expect(p.actionCount).toBe(448);
        expect(p.maxMoves).toBe(300);
        expect(p.encodingVersion).toBe(ENCODING_VERSION);
        expect(p.fixtures).toHaveLength(3);
    });

    it('rejects a file that is not in this format', () => {
        const bad = clone();
        bad.format = 'something-else';
        expect(() => parsePolicy(bad)).toThrow(/not a finity-mlp-v1/);
    });

    it('rejects layers that do not chain, and sizes that disagree with the header', () => {
        const chain = clone();
        chain.layers[1].nin = 15;
        expect(() => parsePolicy(chain)).toThrow();
        const outputs = clone();
        outputs.actionCount = 447;
        expect(() => parsePolicy(outputs)).toThrow(/actionCount/);
        const inputs = clone();
        inputs.obsDim = 430;
        expect(() => parsePolicy(inputs)).toThrow(/obsDim/);
    });
});

describe('logits', () => {
    it("matches the Python side's own answers on its fixtures", () => {
        const p = parsePolicy(tiny);
        for (const f of p.fixtures) {
            const out = logits(p, f.obs);
            expect(out).toHaveLength(448);
            let worst = 0;
            f.logits.forEach((v, i) => { worst = Math.max(worst, Math.abs(out[i] - v)); });
            expect(worst).toBeLessThan(1e-4);
        }
    });

    it('is deterministic and refuses an input of the wrong size', () => {
        const p = parsePolicy(tiny);
        expect(Array.from(logits(p, p.fixtures[0].obs))).toEqual(Array.from(logits(p, p.fixtures[0].obs)));
        expect(() => logits(p, [1, 2, 3])).toThrow(/expects 431/);
    });
});

describe('choosing among legal actions', () => {
    const l = [0.1, 5, 0.3, 2, 2, 9];

    it('greedy takes the best LEGAL logit, ignoring a higher illegal one', () => {
        expect(pickGreedy(l, [0, 2, 3])).toBe(3);
        expect(pickGreedy(l, [0, 1, 2, 3, 4, 5])).toBe(5);
    });

    it('greedy breaks ties toward the lower index and refuses an empty set', () => {
        expect(pickGreedy(l, [3, 4])).toBe(3);
        expect(() => pickGreedy(l, [])).toThrow(/no legal/);
    });

    it('sampling only ever returns legal actions and follows the probabilities', () => {
        let seed = 12345;
        const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
        const counts: Record<number, number> = {};
        for (let i = 0; i < 20000; i++) {
            const a = sampleLegal(l, [1, 3, 4], 1, rand);
            counts[a] = (counts[a] ?? 0) + 1;
        }
        expect(Object.keys(counts).sort()).toEqual(['1', '3', '4']);
        const z = Math.exp(3) + 2 * Math.exp(0);               // softmax over logits 5, 2, 2 (shifted by 3)
        expect(Math.abs(counts[1] / 20000 - Math.exp(3) / z)).toBeLessThan(0.02);
    });

    it('sampling at a tiny temperature is the greedy choice', () => {
        expect(sampleLegal(l, [0, 1, 2, 3], 0.001, () => 0.5)).toBe(pickGreedy(l, [0, 1, 2, 3]));
    });
});

// The real exported network, once you have made one (tools/rl/python/export_policy.py). Skipped until the file exists.
const real = new URL('../../client/public/models/hard-v1.json', import.meta.url);
if (existsSync(real)) {
    describe('the exported Hard network', () => {
        it('loads, fits this build’s board encoding, and reproduces PyTorch on its stored fixtures', () => {
            const p = parsePolicy(JSON.parse(readFileSync(real, 'utf8')));
            const layout = makeLayout(2);
            expect(p.encodingVersion).toBe(ENCODING_VERSION);
            expect(p.obsDim).toBe(layout.obsDim);
            expect(p.actionCount).toBe(layout.actionCount);
            for (const f of p.fixtures) {
                const out = logits(p, f.obs);
                let worst = 0;
                f.logits.forEach((v, i) => { worst = Math.max(worst, Math.abs(out[i] - v)); });
                expect(worst).toBeLessThan(1e-3);
            }
        });
    });
}
