/**
 * @file Replay compact episodes into binary graph training examples with sampled candidate lists and
 * a checked manifest.
 */

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { endianness } from 'node:os';
import { parseArgs } from 'node:util';
import { gunzipSync } from 'node:zlib';
import { applyMove, legalMoves } from '@finity/engine';
import { seededRng } from '@finity/agents';
import { evaluatePosition } from '../../../packages/agents/src/search/evaluate';
import { order } from '../../../packages/agents/src/search/policy';
import { ACTION, GLOBAL, NODE, RELATIONS, STATIONS, VERSION, encode, encodeAction } from '../../../packages/agents/src/graph/features';
import { family, start, outcome, type Episode } from './records';

const { values: opt, positionals: paths } = parseArgs({
    allowPositionals: true, options: {
        split: { type: 'string', default: 'train' }, out: { type: 'string' },
        stride: { type: 'string', default: '2' }, seed: { type: 'string', default: '571' },
    }
});
const split = JSON.parse(readFileSync(new URL('../split.json', import.meta.url), 'utf8'));
assert(opt.split === 'train' || opt.split === 'dev', 'The test families are reserved for matches');
assert(paths.length && opt.out, 'Pass --out <prefix> and at least one episode file');
assert(!existsSync(opt.out + '.json'), 'Choose a new prefix to avoid overwriting a completed dataset');
const stride = Number(opt.stride);
assert(Number.isInteger(stride) && stride >= 1);
const rng = seededRng(Number(opt.seed));
const META = 12, K = 32, KEEP = 20;
const WIDTH = META + STATIONS ** 2 + 4 * (STATIONS * NODE + GLOBAL) + K * (ACTION + 2);
assert.equal(endianness(), 'LE');
const out = openSync(opt.out + '.bin', 'w');
const row = new Float32Array(WIDTH);
const bytes = Buffer.from(row.buffer);
const digest = createHash('sha256');
let rows = 0, games = 0, skipped = 0, moves = 0, duplicates = 0;
const bySize: Record<number, number> = { 2: 0, 3: 0, 4: 0 };
const seen = new Set<string>();

/**
 * Keep the leading actions and target, then sample remaining ranks without replacement.
 *
 * @param count - Number of legal actions.
 * @param target - Target rank in the ordered action list.
 * @returns Chosen ranks and log correction for randomly sampled negatives.
 */
function sample(count: number, target: number) {
    const ids = Array.from({ length: Math.min(count, KEEP) }, (_, i) => i);
    if (target >= KEEP) ids.push(target);
    const need = Math.min(count, K) - ids.length;
    const remaining = Array.from({ length: count - ids.length }, (_, i) => i + KEEP + +(i + KEEP >= target && target >= KEEP));
    for (let i = 0; i < need; i++) {
        const j = i + Math.floor(rng() * (remaining.length - i));
        ids.push(remaining[j]);
        remaining[j] = remaining[i];
    }
    return { ids, correction: remaining.length > need ? Math.log(remaining.length / need) : 0 };
}

/**
 * Verify and replay one unique trajectory, writing eligible rows for finishes and forced draws.
 *
 * @param g - Episode with legal indices and optional separate search recommendations.
 * @returns No value.
 * @throws If the split, action indices or claimed outcome disagree with replay.
 */
function consume(g: Episode) {
    const { size, pattern, indices, winner, recommendations, reason } = g;
    assert(split[opt.split!].includes(family(pattern)), 'Split conflict at ' + pattern);
    assert(indices.length > 0 && g.policy.length === size);
    if (recommendations) assert.equal(recommendations.length, indices.length);
    const key = size + pattern + '/' + indices.join(',');
    if (seen.has(key)) { duplicates++; return; }
    seen.add(key);
    const trainable = reason === 'finish' || reason === 'forced_draw';
    const offset = Math.floor(rng() * stride);
    let state = start(size, pattern);
    for (const [ply, index] of indices.entries()) {
        assert(state.playStatus === 'playing' && !state.winners.length);
        const legal = legalMoves(state);
        const target = legal[recommendations?.[ply] ?? index];
        assert(target && legal[index]);
        const remaining = indices.length - ply;
        if (trainable && (ply % stride === offset || remaining <= 2)) {
            const e = evaluatePosition(state);
            const z = encode(e);
            const choices = order(e, legal);
            const rank = choices.findIndex(c => c.move === target);
            assert(rank >= 0);
            const { ids, correction } = sample(legal.length, rank);
            const actor = state.turnIndex;
            row.fill(0);
            // A perturbed opening still teaches the proposal. Never reward that proposal for a different action.
            const policy = g.policy[actor] ? (target === legal[index] ? 1 : 2) : 0;
            row.set([size, actor, winner, remaining, policy, ids.indexOf(rank),
                ids.length, games, ply, legal.length, rank, correction]);
            let at = META;
            row.set(z.edges, at); at += STATIONS ** 2;
            row.set(z.nodes, at); at += 4 * STATIONS * NODE;
            row.set(z.context, at); at += 4 * GLOBAL;
            for (const j of ids) {
                encodeAction(e, choices[j], j, row, at);
                at += ACTION + 2;
            }
            assert(at <= row.length);
            digest.update(bytes);
            assert.equal(writeSync(out, bytes), bytes.length);
            rows++;
            bySize[size]++;
        }
        state = applyMove(state, legal[index]);
    }
    assert.deepEqual(outcome(state), { winner, reason, hash: g.hash }, g.source + '/' + pattern);
    moves += indices.length;
    if (!trainable) skipped++;
    games++;
}

try {
    for (const path of paths) {
        const input = readFileSync(path);
        const raw = path.endsWith('.gz') ? gunzipSync(input) : input;
        for (const line of raw.toString('utf8').split('\n')) if (line.trim()) {
            consume(JSON.parse(line));
            if (games % 250 === 0) console.log({ games, moves, rows });
        }
    }
} finally { closeSync(out); }
assert(rows > 0);
const info = {
    version: VERSION, split: opt.split, seed: Number(opt.seed), stride,
    games, moves, duplicates, skipped, rows, bySize, sha256: digest.digest('hex'),
    width: WIDTH, meta: META, actions: K, keep: KEEP, stations: STATIONS,
    node: NODE, global: GLOBAL, relations: RELATIONS, action: ACTION
};
writeFileSync(opt.out + '.json', JSON.stringify(info, null, 2) + '\n');
console.log(info);
