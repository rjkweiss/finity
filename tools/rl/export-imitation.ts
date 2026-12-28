/**
 * Finity RL — imitation data: turn recorded games into (position, move) training examples.
 *
 *     npx tsx tools/rl/export-imitation.ts --out data/imitation/medium-v1 [--teacher medium] <records dir or file>...
 *
 * Reads GameRecord JSON files (from `selfplay.ts --records DIR`, or the BGA records in data/records), replays
 * each game through the engine, and at every move writes what the mover saw and what it chose: the observation
 * exactly as the learner sees it (rl-encoding.ts), the legal-move mask and the chosen action index. With
 * --teacher, only the moves of agents whose id or label contains that text are kept (the other side's moves are
 * still replayed, so the positions are right). Exact duplicate games are skipped.
 *
 * Output directory (read by tools/rl/python/imitation_data.py), N = examples:
 *   meta.json         sizes, encoding version, counts, what was skipped and why
 *   binary.u8         N x 408   station and slot features, which are all 0 or 1 (one byte each)
 *   globals.f32       N x 23    the global features, float32 little-endian (some are fractions)
 *   mask.bits         N x 56    legal actions, bit j of byte k = action 8k + j
 *   action.u16        N         the chosen action index
 *   outcome.i8        N         +1 if the mover's side won the game, -1 if it lost, 0 for a draw
 *   value_weight.u8   N         1 if the outcome is a real result (path, forced draw), 0 if not (repetition,
 *                               move cap, concession, unfinished), so a value head is not trained on it
 *   game.u32, ply.u16 N         which game (line of games.jsonl) and which ply each example came from
 *   games.jsonl       one line per game kept
 */

import { mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { applyMove, currentPlayer } from '@finity/engine';
import type { FinityGameState, GameRecord, PlayerColor } from '@finity/engine';
import { ENCODING_VERSION, encodeMove, encodeObservation, legalActions, makeLayout } from './rl-encoding';

export const IMITATION_FORMAT = 'finity-imitation-v1';
/** The learner's move cap; it scales one global feature, so it must match training (train_ppo --max-moves). */
export const MAX_MOVES = 300;
const REAL_RESULTS = new Set(['path_complete', 'forced_draw', 'simultaneous_completion']);

export interface ExportOptions {
    /** Keep only moves by agents whose id or label contains this text (case-insensitive). */
    teacher?: string;
}

export interface ExportResult {
    examples: number;
    games: GameSummary[];
    skipped: Record<string, number>;
    binaryDim: number;
    globalDim: number;
    obsDim: number;
    actionCount: number;
    buffers: Record<'binary' | 'globals' | 'mask' | 'action' | 'outcome' | 'valueWeight' | 'game' | 'ply', Buffer>;
}

export interface GameSummary {
    index: number;
    file: string;
    gameId: string;
    reason: string | null;
    winners: PlayerColor[];
    plies: number;
    examples: number;
    teacherSeats: PlayerColor[];
    skippedMoves: number;
}

/** All .json files under the given paths (directories are searched recursively), sorted. */
export function listRecordFiles(paths: string[]): string[] {
    const out: string[] = [];
    const walk = (p: string): void => {
        if (statSync(p).isDirectory()) {
            for (const name of readdirSync(p).sort()) walk(join(p, name));
        } else if (p.endsWith('.json')) {
            out.push(p);
        }
    };
    paths.forEach(walk);
    return out;
}

export function exportRecords(files: string[], opts: ExportOptions = {}): ExportResult {
    const layout = makeLayout(2);
    const binaryDim = layout.obsDim - 23;
    const maskBytes = Math.ceil(layout.actionCount / 8);
    const teacher = opts.teacher?.toLowerCase();

    const chunks = { binary: [] as Buffer[], globals: [] as Buffer[], mask: [] as Buffer[] };
    const action: number[] = [], outcome: number[] = [], valueWeight: number[] = [], gameIx: number[] = [], plyIx: number[] = [];
    const games: GameSummary[] = [];
    const skipped: Record<string, number> = {};
    const skip = (why: string): void => { skipped[why] = (skipped[why] ?? 0) + 1; };
    const seen = new Set<string>();

    for (const file of files) {
        let rec: GameRecord;
        try {
            rec = JSON.parse(readFileSync(file, 'utf8')) as GameRecord;
        } catch {
            skip('unreadable file');
            continue;
        }
        if (rec?.version !== 1 || !rec.initialState || !Array.isArray(rec.moves)) { skip('not a game record'); continue; }
        if (rec.config.playerColors.length !== 2) { skip('not a 2-player game'); continue; }
        const key = JSON.stringify([rec.pathPattern, rec.moves.map((m) => m.move)]);
        if (seen.has(key)) { skip('duplicate game'); continue; }
        seen.add(key);

        const isTeacher = (c: PlayerColor): boolean => {
            if (!teacher) return true;
            const a = rec.agents?.[c];
            return !!a && `${a.id} ${a.label}`.toLowerCase().includes(teacher);
        };
        const teacherSeats = rec.config.playerColors.filter(isTeacher);
        if (teacherSeats.length === 0) { skip('no teacher seat'); continue; }

        const winners = rec.result?.winners ?? [];
        const reason = rec.result?.reason ?? null;
        const real = reason !== null && REAL_RESULTS.has(reason);
        const index = games.length;
        let s: FinityGameState = structuredClone(rec.initialState);
        let examples = 0, skippedMoves = 0, broken = false;

        for (const rm of rec.moves) {
            const c = currentPlayer(s);
            if (c !== rm.color) { skip('move out of turn (rest of game dropped)'); broken = true; break; }
            if (isTeacher(c)) {
                const legal = legalActions(layout, s, c);
                let idx = -1;
                try { idx = encodeMove(layout, s, c, rm.move); } catch { /* counted below */ }
                if (idx < 0 || !legal.byIndex.has(idx)) {
                    skippedMoves++;
                    skip('move not among the legal moves (example dropped)');
                } else {
                    const obs = encodeObservation(s, c, layout, { maxMoves: MAX_MOVES });
                    const bin = Buffer.alloc(binaryDim);
                    for (let i = 0; i < binaryDim; i++) {
                        const v = obs[i];
                        if (v !== 0 && v !== 1) throw new Error(`feature ${i} is ${v}, not 0 or 1: the encoding changed, update the exporter`);
                        bin[i] = v;
                    }
                    const glob = Buffer.alloc(23 * 4);
                    for (let i = 0; i < 23; i++) glob.writeFloatLE(obs[binaryDim + i], i * 4);
                    const mask = Buffer.alloc(maskBytes);
                    for (const a of legal.indices) mask[a >> 3] |= 1 << (a & 7);
                    chunks.binary.push(bin);
                    chunks.globals.push(glob);
                    chunks.mask.push(mask);
                    action.push(idx);
                    outcome.push(winners.length === 0 ? 0 : winners.includes(c) ? 1 : -1);
                    valueWeight.push(real ? 1 : 0);
                    gameIx.push(index);
                    plyIx.push(s.moveHistory.length);
                    examples++;
                }
            }
            try {
                s = applyMove(s, rm.move);
            } catch {
                skip('move the engine refused (rest of game dropped)');
                broken = true;
                break;
            }
        }
        if (examples === 0) { skip(broken ? 'broken game with no examples' : 'game with no teacher examples'); continue; }
        games.push({ index, file, gameId: rec.gameId, reason, winners, plies: rec.moves.length, examples, teacherSeats, skippedMoves });
    }

    const typed = (values: number[], Ctor: Uint8ArrayConstructor | Uint16ArrayConstructor | Uint32ArrayConstructor | Int8ArrayConstructor) =>
        Buffer.from(new Ctor(values).buffer);
    return {
        examples: action.length,
        games,
        skipped,
        binaryDim,
        globalDim: 23,
        obsDim: layout.obsDim,
        actionCount: layout.actionCount,
        buffers: {
            binary: Buffer.concat(chunks.binary),
            globals: Buffer.concat(chunks.globals),
            mask: Buffer.concat(chunks.mask),
            action: typed(action, Uint16Array),
            outcome: typed(outcome, Int8Array),
            valueWeight: typed(valueWeight, Uint8Array),
            game: typed(gameIx, Uint32Array),
            ply: typed(plyIx, Uint16Array),
        },
    };
}

export function writeDataset(dir: string, r: ExportResult, extra: Record<string, unknown> = {}): void {
    mkdirSync(dir, { recursive: true });
    const files: Record<string, Buffer> = {
        'binary.u8': r.buffers.binary, 'globals.f32': r.buffers.globals, 'mask.bits': r.buffers.mask,
        'action.u16': r.buffers.action, 'outcome.i8': r.buffers.outcome, 'value_weight.u8': r.buffers.valueWeight,
        'game.u32': r.buffers.game, 'ply.u16': r.buffers.ply,
    };
    for (const [name, buf] of Object.entries(files)) writeFileSync(join(dir, name), buf);
    writeFileSync(join(dir, 'games.jsonl'), r.games.map((g) => JSON.stringify(g)).join('\n') + (r.games.length ? '\n' : ''));
    writeFileSync(join(dir, 'meta.json'), JSON.stringify({
        format: IMITATION_FORMAT,
        encodingVersion: ENCODING_VERSION,
        obsDim: r.obsDim,
        actionCount: r.actionCount,
        binaryDim: r.binaryDim,
        globalDim: r.globalDim,
        maskBytes: Math.ceil(r.actionCount / 8),
        maxMoves: MAX_MOVES,
        examples: r.examples,
        games: r.games.length,
        skipped: r.skipped,
        ...extra,
    }, null, 2));
}

function main(argv: string[]): void {
    let out = '';
    let teacher: string | undefined;
    const inputs: string[] = [];
    for (let i = 0; i < argv.length; i++) {
        if (argv[i] === '--out') out = argv[++i];
        else if (argv[i] === '--teacher') teacher = argv[++i];
        else inputs.push(argv[i]);
    }
    if (!out || inputs.length === 0) {
        console.error('usage: npx tsx tools/rl/export-imitation.ts --out DIR [--teacher TEXT] <records dir or file>...');
        process.exit(2);
    }
    const files = listRecordFiles(inputs);
    const t0 = Date.now();
    const r = exportRecords(files, { teacher });
    writeDataset(out, r, { teacher: teacher ?? null, inputs, createdAt: new Date().toISOString() });
    console.log(`${files.length} files -> ${r.games.length} games, ${r.examples.toLocaleString()} examples in ${out} (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
    for (const [why, n] of Object.entries(r.skipped)) console.log(`  skipped: ${why}: ${n}`);
}

// Same entry-point test as selfplay.ts and build-records.ts.
if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) main(process.argv.slice(2));
