/**
 * @file Export a frozen graph embedding and complete legal action lists for four-player response
 * policy fitting.
 */

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { endianness } from 'node:os';
import { parseArgs } from 'node:util';
import { gunzipSync } from 'node:zlib';
import { applyMove, legalMoves, type FinityGameState, type MoveAction } from '@finity/engine';
import { defaultModel } from '@finity/agents';
import { evaluatePosition } from '../../../packages/agents/src/search/evaluate';
import { order } from '../../../packages/agents/src/search/policy';
import { ACTION, STATIONS, encodeAction } from '../../../packages/agents/src/graph/features';
import { family, start, outcome, type Episode } from './records';

type RecordRow = Episode & {
    id: string;
    p?: number;
    hero?: number;
    players?: string[];
    arm?: string;
    played?: number[];
    traces?: [number, unknown][];
};

type Label = {
    id: string;
    source: string;
    arm: string;
    j: number;
    script: boolean;
    win: boolean;
    reason: Episode['reason'];
    result: number;
};

const { values: opt, positionals: files } = parseArgs({
    allowPositionals: true, options: {
        out: { type: 'string' }, rounds: { type: 'string', default: '9' },
        arms: { type: 'string' }, different: { type: 'boolean' },
        search: { type: 'boolean' }, marked: { type: 'boolean' }, bridge: { type: 'string' },
    }
});
const rounds = Number(opt.rounds);
assert(Number.isSafeInteger(rounds) && rounds > 0 && files.length && opt.out, 'Provide --out PREFIX and episode files');
assert(endianness() === 'LE' && ['.bin', '.json', '.jsonl'].every(s => !existsSync(opt.out + s)),
    'Use a new output prefix on a little-endian machine');
const arms = new Set(opt.arms?.split(','));
const bridges = new Set(opt.bridge?.split(','));
const allowed = JSON.parse(readFileSync(new URL('../split.json', import.meta.url), 'utf8')).train.slice(0, 56);
const model = defaultModel();
const bytes = readFileSync('packages/agents/src/graph/checkpoint.json');
const { hidden, seats } = JSON.parse(bytes.toString()) as { hidden: number; seats: number };
const width = seats + 2 * hidden + ACTION;

/**
 * Fingerprint exported bytes.
 *
 * @param b - Exact byte buffer to identify.
 * @returns Hexadecimal SHA-256 digest.
 */
const hash = (b: Buffer) => createHash('sha256').update(b).digest('hex');

/**
 * Label an action for inspection of the response dataset.
 *
 * @param m - Engine action to display.
 * @returns Compact piece, station or slot notation.
 */
function name(m: MoveAction) {
    const x = m.pieceToAdd ?? m.pieceToRemove!;
    if (x.type === 'ring') return x.size + m.station;
    if (x.type === 'basePost') return '@' + x.toStation;
    if (x.type === 'blocker') {
        const old = m.pieceToRemove;
        return m.type === 'remove' ? '!' + x.slotId : 'X' + (old?.type === 'blocker' ? old.slotId + '>' : '') + x.slotId;
    }
    const op = m.type === 'replace' ? '~' : m.type === 'remove' ? '-' : '';
    return op + x.fromStation + '>' + x.toStation + x.color + '#' + x.slotId;
}

/**
 * Pack all legal actions in priority order with parent scores and endpoint features.
 *
 * @param s - Position before the selected move.
 * @param legal - Full engine action list for this turn.
 * @param key - Position identifier shared across continuations.
 * @param pattern - Episode's pattern string.
 * @param history - Legal move indices leading to this state.
 * @returns Sample containing history, labels, action groups, features and legal indices.
 * @throws If ordering fails to preserve the legal move set.
 */
function encode(s: FinityGameState, legal: MoveAction[], key: string, pattern: string, history: number[]) {
    const p = s.turnIndex;
    const e = evaluatePosition(s);
    const z = model.forward(e);
    const choices = order(e, legal);
    const matrix = new Float32Array(width * choices.length);
    const score = model.score(e, choices, z);
    const row = new Float32Array(ACTION + 2);
    const indexes = choices.map(c => legal.indexOf(c.move));
    assert(new Set(indexes).size === legal.length && !indexes.includes(-1));
    for (const [j, c] of choices.entries()) {
        const at = j * width;
        encodeAction(e, c, j, row, 0);
        matrix.set(z.seats.subarray(p * seats, (p + 1) * seats), at);
        for (let i = 0; i < 2; i++) {
            const k = (p * STATIONS + row[i]) * hidden;
            matrix.set(z.stations.subarray(k, k + hidden), at + seats + i * hidden);
        }
        matrix.set(row.subarray(2), at + seats + 2 * hidden);
    }
    return {
        key, p, pattern, round: 1 + (history.length >> 2), history,
        groups: choices.map(c => c.group), moves: choices.map(c => name(c.move)), indexes, matrix,
        parent: score.map(v => +v.toFixed(6)), labels: [] as Label[],
    };
}

const samples = new Map<string, ReturnType<typeof encode>>();
const ids = new Set<string>();
const sources: Record<string, number> = Object.create(null);
for (const path of files) {
    const raw = readFileSync(path);
    const lines = (path.endsWith('.gz') ? gunzipSync(raw) : raw).toString('utf8').trim().split('\n');
    for (const line of lines) {
        const g = JSON.parse(line) as RecordRow;
        const arm = g.arm ?? g.source;
        if (arms.size && !arms.has(arm)) continue;
        assert(g.size === 4 && allowed.includes(family(g.pattern)), 'Only the first 56 four-player training families are eligible');
        if (opt.different && g.pattern[0] === g.pattern[1]) continue;
        const single = g.players?.filter(player => player === 'hard').length === 1;
        const p = g.p ?? g.hero ?? (single ? g.players?.indexOf('hard') : undefined);
        if (opt.search && (p === 0 || p === 2)) continue;
        assert((p === 1 || p === 3) && g.policy[p], 'Each game needs a supervised responding player');
        assert(g.id && !ids.has(g.id), 'Game IDs must be unique');
        if (g.recommendations) assert.equal(g.indices.length, g.recommendations.length, 'Expected a recommendation per ply');
        ids.add(g.id);
        sources[arm] = (sources[arm] ?? 0) + 1;
        let s = start(4, g.pattern);
        for (const [i, k] of g.indices.entries()) {
            const legal = legalMoves(s);
            assert(s.playStatus === 'playing' && !s.winners.length && Number.isInteger(k) && legal[k]);
            const recommended = g.recommendations?.[i] ?? k;
            assert(Number.isInteger(recommended) && legal[recommended], 'Invalid search recommendation');
            if (i < 4 * rounds && s.turnIndex === p) {
                const trace = g.traces?.find(([at]) => at === i);
                // Experimental trajectories can contain explicit intervention indices or tagged moves.
                // Unmarked search data trains only on recommendations that were actually played.
                const tagged = trace && (typeof trace[1] === 'string' || Array.isArray(trace[1]));
                const label = opt.search ? recommended === k : !!(tagged || g.played?.includes(i));
                if ((!opt.marked || label) && (!bridges.has(arm) || Array.isArray(trace?.[1]))) {
                    const history = g.indices.slice(0, i);
                    const key = g.pattern + '/' + p + '/' + history.join('/');
                    const sample = samples.get(key) ?? encode(s, legal, key, g.pattern, history);
                    samples.set(key, sample);
                    const j = sample.indexes.indexOf(k);
                    assert(j >= 0 && sample.moves[j] === name(legal[k]));
                    sample.labels.push({
                        id: g.id, source: g.source, arm, j, script: label,
                        win: g.winner === p, reason: g.reason, result: g.winner
                    });
                }
            }
            s = applyMove(s, legal[k]);
        }
        // Validate the outcome before writing a single label to disk.
        assert.deepEqual(outcome(s), { reason: g.reason, winner: g.winner, hash: g.hash });
    }
}
assert(samples.size && [...samples.values()].some(s => s.labels.some(l => l.script && l.win)),
    'No winning labels. For regular bot episodes use --search');
const dx = openSync(opt.out + '.bin', 'wx');
const dy = openSync(opt.out + '.jsonl', 'wx');
const digest = createHash('sha256');
let at = 0;
try {
    for (const key of [...samples.keys()].sort()) {
        const { indexes: _indexes, matrix, ...sample } = samples.get(key)!;
        const b = Buffer.from(matrix.buffer);
        assert.equal(writeSync(dx, b), b.length);
        digest.update(b);
        sample.labels.sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
        const line = JSON.stringify({ ...sample, offset: at }) + '\n';
        assert.equal(writeSync(dy, line), Buffer.byteLength(line));
        at += sample.moves.length;
    }
} finally {
    closeSync(dx);
    closeSync(dy);
}
const meta = {
    width, part: 'train', rounds, matches: ids.size, decisions: samples.size,
    choices: at, sources, parent: hash(bytes), sha256: digest.digest('hex'),
    labels: hash(readFileSync(opt.out + '.jsonl'))
};
writeFileSync(opt.out + '.json', JSON.stringify(meta, null, 2) + '\n', { flag: 'wx' });
console.log(meta);
