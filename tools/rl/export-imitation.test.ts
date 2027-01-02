import { describe, expect, it } from 'vitest';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { applyMove, createGame, currentPlayer, generatePathPattern } from '@finity/engine';
import type { FinityGameState, GameRecord, PlayerColor } from '@finity/engine';
import { RandomAgent, createBuiltinAgent, seededRng } from '@finity/agents';
import { encodeMove, encodeObservation, legalActions, makeLayout } from './rl-encoding';
import { MAX_MOVES, exportRecords, listRecordFiles, writeDataset } from './export-imitation';

const layout = makeLayout(2);
const AGENTS = {
    cyan: { id: 'ai-minimax-easy', type: 'ai-builtin' as const, label: 'Minimax (easy)', author: 'test' },
    yellow: { id: 'ai-random', type: 'ai-builtin' as const, label: 'Random', author: 'test' },
};

/** A real game, Easy (cyan) against random (yellow), as a GameRecord. */
async function recordGame(seed: number): Promise<GameRecord> {
    const initial = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, generatePathPattern(seededRng(seed)));
    const agents = { cyan: createBuiltinAgent('easy', 2, seed), yellow: new RandomAgent({ rng: seededRng(seed + 1) }) };
    const ac = new AbortController();
    let s: FinityGameState = structuredClone(initial);
    const moves: GameRecord['moves'] = [];
    while (s.playStatus === 'playing' && s.moveHistory.length < 300) {
        const c = currentPlayer(s) as 'cyan' | 'yellow';
        const move = await agents[c].move(c, structuredClone(s), { signal: ac.signal, moveIndex: s.moveHistory.length });
        moves.push({ move, color: c, timestamp: 0, moveIndex: s.moveHistory.length });
        s = applyMove(s, move);
    }
    return {
        version: 1, gameId: `g${seed}`, timestamp: 0, config: initial.config, pathPattern: initial.pathPattern,
        initialState: initial, agents: AGENTS, moves,
        result: s.playStatus === 'over' ? {
            winners: s.winners, finalState: s, totalMoves: moves.length, durationMs: 0,
            reason: s.endReason === 'simultaneous_completion' ? 'path_complete' : s.endReason ?? 'path_complete',
        } : null,
    } as GameRecord;
}

function writeRecords(records: GameRecord[]): string {
    const dir = mkdtempSync(join(tmpdir(), 'imitation-'));
    records.forEach((r, i) => writeFileSync(join(dir, `r${String(i).padStart(2, '0')}.json`), JSON.stringify(r)));
    return dir;
}

describe('exportRecords', () => {
    it('writes one example per move, each exactly what the mover saw and chose', async () => {
        const rec = await recordGame(3);
        const out = exportRecords(listRecordFiles([writeRecords([rec])]));
        expect(out.examples).toBe(rec.moves.length);
        expect(out.skipped).toEqual({});
        let s: FinityGameState = structuredClone(rec.initialState);
        rec.moves.forEach((rm, k) => {
            const c = currentPlayer(s) as PlayerColor;
            const obs = encodeObservation(s, c, layout, { maxMoves: MAX_MOVES });
            for (let i = 0; i < out.binaryDim; i++) expect(out.buffers.binary[k * out.binaryDim + i]).toBe(obs[i]);
            for (let i = 0; i < 23; i++) expect(out.buffers.globals.readFloatLE((k * 23 + i) * 4)).toBe(obs[out.binaryDim + i]);
            const a = out.buffers.action.readUInt16LE(k * 2);
            expect(a).toBe(encodeMove(layout, s, c, rm.move));
            const legal = legalActions(layout, s, c).indices;
            const marked: number[] = [];
            for (let j = 0; j < layout.actionCount; j++) if (out.buffers.mask[k * 56 + (j >> 3)] & (1 << (j & 7))) marked.push(j);
            expect(marked).toEqual([...legal].sort((x, y) => x - y));
            const won = rec.result!.winners.includes(c), lost = rec.result!.winners.length > 0 && !won;
            expect(out.buffers.outcome.readInt8(k)).toBe(won ? 1 : lost ? -1 : 0);
            s = applyMove(s, rm.move);
        });
    }, 60_000);

    it('keeps only the teacher\'s moves, and skips duplicates and other board sizes', async () => {
        const rec = await recordGame(5);
        const three = { ...rec, config: { ...rec.config, playerColors: ['cyan', 'yellow', 'red'] } } as GameRecord;
        const out = exportRecords(listRecordFiles([writeRecords([rec, rec, three])]), { teacher: 'EASY' });
        expect(out.examples).toBe(rec.moves.filter((m) => m.color === 'cyan').length);
        expect(out.games[0].teacherSeats).toEqual(['cyan']);
        expect(out.skipped).toEqual({ 'duplicate game': 1, 'not a 2-player game': 1 });
    }, 60_000);

    it('drops the rest of a game whose moves go out of turn, keeping what came before', async () => {
        const rec = await recordGame(7);
        const broken = structuredClone(rec);
        broken.moves[4].color = broken.moves[4].color === 'cyan' ? 'yellow' : 'cyan';
        const out = exportRecords(listRecordFiles([writeRecords([broken])]));
        expect(out.examples).toBe(4);
        expect(out.skipped['move out of turn (rest of game dropped)']).toBe(1);
    }, 60_000);

    it('writes every file at the right size, with a meta.json that describes them', async () => {
        const rec = await recordGame(9);
        const out = exportRecords(listRecordFiles([writeRecords([rec])]));
        const dir = mkdtempSync(join(tmpdir(), 'imitation-out-'));
        writeDataset(dir, out, { teacher: null });
        const n = out.examples;
        const sizes: Record<string, number> = { 'binary.u8': n * 408, 'globals.f32': n * 92, 'mask.bits': n * 56, 'action.u16': n * 2,
            'outcome.i8': n, 'value_weight.u8': n, 'game.u32': n * 4, 'ply.u16': n * 2 };
        for (const [name, size] of Object.entries(sizes)) expect(readFileSync(join(dir, name)).length).toBe(size);
        const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'));
        expect([meta.format, meta.obsDim, meta.actionCount, meta.binaryDim, meta.examples, meta.games]).toEqual(['finity-imitation-v1', 431, 448, 408, n, 1]);
        expect(readFileSync(join(dir, 'games.jsonl'), 'utf8').trim().split('\n')).toHaveLength(1);
    }, 60_000);
});
