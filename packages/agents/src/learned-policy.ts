/**
 * Finity — learned policy: the weights file format and the forward pass.
 *
 * The network trained in tools/rl/python is a small MLP (431 -> 256 -> 256 -> 448, tanh), about 290,000
 * numbers. At that size a plain loop in TypeScript takes well under a millisecond per move, so the browser needs
 * no ONNX runtime, no WebAssembly and no bundler setup: tools/rl/python/export_policy.py writes the weights to a
 * JSON file and this file reads them back. Nothing here depends on the engine, so it is easy to test.
 *
 * File layout ("finity-mlp-v1"):
 *   {
 *     "format": "finity-mlp-v1",
 *     "encodingVersion": 1,            // must equal ENCODING_VERSION in rl-encoding.ts
 *     "obsDim": 431, "actionCount": 448, "maxMoves": 300,
 *     "layers": [ { "nin": 431, "nout": 256, "w": "<base64>", "b": "<base64>" }, ... ],
 *     "meta": { ... },                 // run name, training steps, and so on; informational
 *     "fixtures": [ { "obs": [...], "logits": [...] } ]   // PyTorch's own answers, for the parity test
 *   }
 * "w" is the weight matrix row by row, [nout][nin], as little-endian float32 in base64 (PyTorch's own layout for
 * nn.Linear). Every layer except the last is followed by tanh; the last is linear and gives one logit per action.
 */

export const LEARNED_FORMAT = 'finity-mlp-v1';

export interface LearnedLayer {
    nin: number;
    nout: number;
    /** [nout][nin], row-major. */
    w: Float32Array;
    b: Float32Array;
}

export interface LearnedFixture {
    obs: number[];
    logits: number[];
}

export interface LearnedPolicy {
    encodingVersion: number;
    obsDim: number;
    actionCount: number;
    /** The move cap the network was trained with; it scales one input feature. */
    maxMoves: number;
    layers: LearnedLayer[];
    meta: Record<string, unknown>;
    fixtures: LearnedFixture[];
}

/** Decode base64 little-endian float32 (works in browsers and Node). */
export function decodeFloat32(base64: string): Float32Array {
    const bin = atob(base64);
    if (bin.length % 4 !== 0) throw new Error(`float32 data is ${bin.length} bytes, not a multiple of 4`);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const out = new Float32Array(bin.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
}

/** Check and decode a parsed JSON weights file. Throws a message that says what is wrong. */
export function parsePolicy(raw: unknown): LearnedPolicy {
    const r = raw as Record<string, any> | null;
    if (!r || r.format !== LEARNED_FORMAT) throw new Error(`not a ${LEARNED_FORMAT} weights file`);
    if (!Array.isArray(r.layers) || r.layers.length < 1) throw new Error('weights file has no layers');

    const layers: LearnedLayer[] = r.layers.map((l: any, i: number) => {
        const w = decodeFloat32(l.w);
        const b = decodeFloat32(l.b);
        if (w.length !== l.nin * l.nout) throw new Error(`layer ${i}: ${w.length} weights, expected ${l.nin} x ${l.nout}`);
        if (b.length !== l.nout) throw new Error(`layer ${i}: ${b.length} biases, expected ${l.nout}`);
        return { nin: l.nin, nout: l.nout, w, b };
    });
    for (let i = 1; i < layers.length; i++) {
        if (layers[i].nin !== layers[i - 1].nout) throw new Error(`layer ${i} takes ${layers[i].nin} inputs but layer ${i - 1} gives ${layers[i - 1].nout}`);
    }
    if (layers[0].nin !== r.obsDim) throw new Error(`first layer takes ${layers[0].nin} inputs, file says obsDim ${r.obsDim}`);
    if (layers[layers.length - 1].nout !== r.actionCount) throw new Error(`last layer gives ${layers[layers.length - 1].nout} outputs, file says actionCount ${r.actionCount}`);

    return {
        encodingVersion: r.encodingVersion,
        obsDim: r.obsDim,
        actionCount: r.actionCount,
        maxMoves: r.maxMoves,
        layers,
        meta: r.meta ?? {},
        fixtures: r.fixtures ?? [],
    };
}

/** The network's raw output: one logit per action index. */
export function logits(policy: LearnedPolicy, obs: ArrayLike<number>): Float32Array {
    if (obs.length !== policy.obsDim) throw new Error(`observation has ${obs.length} values, network expects ${policy.obsDim}`);
    let a: ArrayLike<number> = obs;
    const last = policy.layers.length - 1;
    for (let li = 0; li <= last; li++) {
        const { nin, nout, w, b } = policy.layers[li];
        const y = new Float32Array(nout);
        for (let o = 0; o < nout; o++) {
            let s = b[o];
            const row = o * nin;
            for (let i = 0; i < nin; i++) s += w[row + i] * a[i];
            y[o] = li < last ? Math.tanh(s) : s;
        }
        a = y;
    }
    return a as Float32Array;
}

/** The legal action with the highest logit; the lowest index wins a tie. */
export function pickGreedy(l: ArrayLike<number>, legal: readonly number[]): number {
    if (legal.length === 0) throw new Error('no legal actions to choose from');
    let best = legal[0];
    for (const idx of legal) if (l[idx] > l[best]) best = idx;
    return best;
}

/** Draw a legal action from softmax(logits / temperature), restricted to the legal actions. */
export function sampleLegal(l: ArrayLike<number>, legal: readonly number[], temperature: number, rand: () => number): number {
    if (legal.length === 0) throw new Error('no legal actions to choose from');
    let max = -Infinity;
    for (const idx of legal) if (l[idx] > max) max = l[idx];
    const weights = legal.map((idx) => Math.exp((l[idx] - max) / temperature));
    let r = rand() * weights.reduce((x, y) => x + y, 0);
    for (let k = 0; k < legal.length; k++) {
        r -= weights[k];
        if (r <= 0) return legal[k];
    }
    return legal[legal.length - 1];
}
