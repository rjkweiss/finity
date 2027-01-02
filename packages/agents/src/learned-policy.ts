/**
 * @file Decode exported feed-forward policy weights and score or sample legal actions without a
 * training runtime.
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

/**
 * Decode packed little-endian weights in Node or the browser.
 *
 * @param base64 - Base64-encoded parameter bytes.
 * @returns Float32 values in export order.
 */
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

/**
 * Validate the export format and decode the dense layers.
 *
 * @param raw - Parsed JSON value from a policy export.
 * @returns Policy weights and the encoder metadata needed for inference.
 * @throws If the format, shapes or payloads are inconsistent.
 */
export function parsePolicy(raw: unknown): LearnedPolicy {
    type EncodedPolicy = Omit<LearnedPolicy, 'layers'> & {
        format: string;
        layers: { nin: number; nout: number; w: string; b: string }[];
    };
    const r = raw as EncodedPolicy | null;
    if (!r || r.format !== LEARNED_FORMAT) throw new Error(`not a ${LEARNED_FORMAT} weights file`);
    if (!Array.isArray(r.layers) || r.layers.length < 1) throw new Error('weights file has no layers');

    const layers: LearnedLayer[] = r.layers.map((l, i) => {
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

/**
 * Run the policy network without masking its outputs.
 *
 * @param policy - Decoded network parameters.
 * @param obs - Encoded observation matching the policy input width.
 * @returns One unnormalized score per action ID.
 */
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

/**
 * Find the best score among allowed actions.
 *
 * @param l - Logits indexed by action ID.
 * @param legal - Nonempty list of allowed IDs.
 * @returns First maximum in legal order, the lowest ID when sorted.
 * @throws If the legal list is empty.
 */
export function pickGreedy(l: ArrayLike<number>, legal: readonly number[]): number {
    if (legal.length === 0) throw new Error('no legal actions to choose from');
    let best = legal[0];
    for (const idx of legal) if (l[idx] > l[best]) best = idx;
    return best;
}

/**
 * Sample a temperature-scaled softmax over the mask.
 *
 * @param l - Logits indexed by action ID.
 * @param legal - Nonempty list of allowed IDs.
 * @param temperature - Positive divisor applied to logits.
 * @param rand - Generator producing fractions in [0, 1).
 * @returns A legal action ID drawn from the normalized scores.
 * @throws If the legal list is empty.
 */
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
