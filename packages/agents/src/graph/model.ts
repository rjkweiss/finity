/**
 * @file Run graph inference from row-major PyTorch exports using typed arrays in Node and the
 * browser.
 */
import { ACTION, encode, encodeAction, GLOBAL, NODE, RELATIONS, STATIONS, VERSION, type Graph } from './features';
import type { Evaluation } from '../search/evaluate';
import type { Choice } from '../search/policy';

export interface Checkpoint {
    name: string;
    version: number;
    hidden: number;
    seats: number;
    layers: number;
    policy: number;
    scale: number[];
    ablate: boolean;
    weights: Record<string, number[]>;
}

/**
 * Validate a checkpoint array and convert it to single precision.
 *
 * @param data - Raw numeric array.
 * @param length - Expected element count.
 * @param key - Parameter name for error messages.
 * @returns Packed Float32 values.
 * @throws If the length is wrong or a weight is nonfinite or outside the accepted range.
 */
function read(data: number[], length: number, key: string) {
    if (!Array.isArray(data) || data.length !== length || !data.every(v => Number.isFinite(v) && Math.abs(v) < 1000)) {
        throw new Error('Invalid graph weights for ' + key);
    }
    return new Float32Array(data);
}

class Linear {
    private readonly weights: Float32Array;
    private readonly biases: Float32Array;

    /**
     * Load a dense layer's row-major weights and optional bias.
     *
     * @param w - Checkpoint tensors keyed by parameter name.
     * @param key - Layer prefix before the weight and bias suffixes.
     * @param width - Input feature count.
     * @param height - Output feature count.
     * @param bias - Whether to load a bias vector, true by default.
     */
    constructor(w: Checkpoint['weights'], key: string, readonly width: number, readonly height: number, bias = true) {
        this.weights = read(w[key + '.weight'], width * height, key);
        this.biases = bias ? read(w[key + '.bias'], height, key) : new Float32Array(height);
    }

    /**
     * Write rectified affine outputs, optionally adding a residual before rectification.
     *
     * @param x - Packed input features.
     * @param from - Input element offset.
     * @param dest - Output buffer.
     * @param at - Destination element offset.
     * @param residual - Add the first height input elements to the respective outputs.
     * @returns No value.
     */
    activate(x: Float32Array, from: number, dest: Float32Array, at: number, residual = false) {
        const { width, height, weights, biases } = this;
        for (let i = 0, k = 0; i < height; i++) {
            let value = biases[i] + (residual ? x[from + i] : 0);
            for (let j = 0; j < width; j++) value += weights[k++] * x[from + j];
            dest[at + i] = Math.max(0, value);
        }
    }

    /**
     * Apply the first row of a bias-free prediction head.
     *
     * @param x - Feature vector.
     * @param offset - First element to read, default zero.
     * @returns Scalar dot product.
     */
    dot(x: Float32Array, offset = 0) {
        let y = 0;
        for (let i = 0; i < this.width; i++) y += this.weights[i] * x[offset + i];
        return y;
    }
}

interface Embedding {
    values: number[];
    stations: Float32Array;
    seats: Float32Array;
}

const relations = Array.from({ length: 1 << RELATIONS }, (_, mask) =>
    Array.from({ length: RELATIONS }, (_, i) => i).filter(i => mask & (1 << i)));

/** Immutable after construction. Search caches are scoped to a single turn, never to a model. */
export class GraphModel {
    readonly name: string;
    private readonly input: Linear;
    private readonly messages: Linear[];
    private readonly seat: Linear;
    private readonly outcome: Linear;
    private readonly action: Linear;
    private readonly logit: Linear;
    private readonly scale: Float32Array;

    /**
     * Build a graph network from a full checkpoint.
     *
     * @param data - Exported dimensions, relation scales and learned tensors.
     * @throws If the version, architecture, ablation flag or parameters are incompatible.
     */
    constructor(data: Checkpoint) {
        const { hidden: h, layers, seats: s, policy: p, weights: w } = data;
        if (data.version !== VERSION || data.ablate !== false || typeof data.name !== 'string' ||
            ![h, s, p, layers].every(v => Number.isInteger(v) && v > 0 && v <= 128) || layers > 6) {
            throw new Error('Incompatible graph checkpoint');
        }
        this.name = data.name;
        this.scale = read(data.scale, RELATIONS, 'scale');
        this.input = new Linear(w, 'embed', NODE, h);
        this.messages = Array.from({ length: layers }, (_, i) => new Linear(w, 'conv.' + i, (RELATIONS + 1) * h, h));
        this.seat = new Linear(w, 'seat', GLOBAL + 4 * h, s);
        this.outcome = new Linear(w, 'value', s, 1, false);
        this.action = new Linear(w, 'action', s + 2 * h + ACTION, p);
        this.logit = new Linear(w, 'policy', p, 1, false);
    }

    /**
     * Encode a position and propagate station messages.
     *
     * @param e - Evaluation of the current position.
     * @returns Per-seat logits and reusable station and seat features.
     */
    forward(e: Evaluation): Embedding {
        return this.propagate(encode(e));
    }

    /**
     * Aggregate relation-specific messages and pool features for each seat.
     *
     * @param graph - Graph containing relation bits, node features and seat context.
     * @returns Embeddings and seat-ordered logits with negative infinity for retired players.
     */
    propagate({ edges, nodes, context }: Graph): Embedding {
        const h = this.input.height, n = context.length / GLOBAL;
        const total = n * STATIONS;
        let x = new Float32Array(total * h), next = new Float32Array(total * h);
        const input = new Float32Array(this.messages[0].width);
        for (let i = 0; i < total; i++) {
            if (nodes[i * NODE]) this.input.activate(nodes, i * NODE, x, i * h);
        }
        for (const layer of this.messages) {
            for (let i = 0; i < total; i++) {
                if (!nodes[i * NODE]) continue;
                const station = i % STATIONS;
                input.fill(0, h);
                for (let k = 0; k < h; k++) input[k] = x[i * h + k];
                for (let j = 0; j < STATIONS; j++) {
                    const mask = edges[station * STATIONS + j];
                    if (!mask) continue;
                    const neighbor = (i - station + j) * h;
                    for (const r of relations[mask]) {
                        const begin = (1 + r) * h;
                        for (let k = 0; k < h; k++) input[begin + k] += x[neighbor + k] * this.scale[r];
                    }
                }
                layer.activate(input, 0, next, i * h, true);
            }
            [x, next] = [next, x];
        }
        const values: number[] = [];
        const seats = new Float32Array(n * this.seat.height);
        const pool = new Float32Array(this.seat.width);
        for (let i = 0; i < n; i++) {
            if (!context[i * GLOBAL + 3]) {
                values.push(-Infinity);
                continue;
            }
            pool.fill(0);
            pool.set(context.subarray(i * GLOBAL, (i + 1) * GLOBAL));
            for (let j = 0; j < STATIONS; j++) {
                const station = i * STATIONS + j;
                const base = nodes[station * NODE + 1];
                for (let k = 0; k < h; k++) {
                    const v = x[station * h + k];
                    pool[GLOBAL + k] += .25 * v;
                    pool[GLOBAL + h + k] = Math.max(pool[GLOBAL + h + k], v);
                    if (base) pool[GLOBAL + 2 * h + k] = v;
                    if (j === 0) pool[GLOBAL + 3 * h + k] = v;
                }
            }
            this.seat.activate(pool, 0, seats, i * this.seat.height);
            values.push(this.outcome.dot(seats, i * this.seat.height));
        }
        return { values, stations: x, seats };
    }

    /**
     * Run the action head with rank as an input feature.
     *
     * @param e - Evaluation of the current position.
     * @param choices - Candidates in static priority order before any learned reordering.
     * @param z - Matching precomputed embedding, computed on demand if omitted.
     * @returns One unnormalized policy score per candidate, in input order.
     */
    score(e: Evaluation, choices: readonly Choice[], z = this.forward(e)): number[] {
        const i = e.position.state.turnIndex;
        const h = this.input.height, width = this.seat.height;
        const row = new Float32Array(ACTION + 2);
        const joint = new Float32Array(this.action.width);
        const out = new Float32Array(this.action.height);
        joint.set(z.seats.subarray(i * width, (i + 1) * width));
        return choices.map((c, rank) => {
            encodeAction(e, c, rank, row, 0);
            for (let k = 0; k < 2; k++) {
                const start = (i * STATIONS + row[k]) * h;
                for (let j = 0; j < h; j++) joint[width + k * h + j] = z.stations[start + j];
            }
            for (let j = 0; j < ACTION; j++) joint[width + 2 * h + j] = row[2 + j];
            this.action.activate(joint, 0, out, 0);
            return this.logit.dot(out);
        });
    }
}
