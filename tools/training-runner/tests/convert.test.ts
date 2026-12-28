import { describe, expect, it } from 'vitest';
import { applyMove, currentPlayer, legalMoves, type GameRecord } from '@finity/engine';
import { GameRecorder } from '@finity/recorder';
import probes from '../probes.json';
import { convertRecord } from '../src/convert';
import { start } from '../src/records';

function played() {
    const r = new GameRecorder({
        gameId: 'private-id', agents: {} as GameRecord['agents'],
        metadata: { note: 'private-note' }
    });
    const { indices, pattern } = probes[0];
    let s = start(2, pattern);
    r.begin(s);
    for (const j of indices) {
        const m = legalMoves(s)[j], color = currentPlayer(s);
        s = applyMove(s, m);
        r.recordMove(m, color, s);
    }
    r.finalize({
        finalState: s, winners: s.winners, totalMoves: indices.length,
        durationMs: 500, reason: 'path_complete'
    });
    return r.toRecord()!;
}

describe('optional import of locally exported games', () => {
    it('replays the exact legal trajectory, removes personal metadata and makes imitation opt-in', () => {
        const json = JSON.stringify(played());
        const result = convertRecord(json);
        expect(result.indices).toEqual(probes[0].indices);
        expect(result.policy).toEqual([false, false]);
        expect(result.winner).toBe(1);
        expect(JSON.stringify(result)).not.toContain('private-');
        expect(convertRecord(json, true).policy).toEqual([true, true]);
    });

    it('rejects incomplete, illegal and inconsistent games', () => {
        const g = played();
        expect(() => convertRecord(JSON.stringify({ ...g, result: null }))).toThrow();
        expect(() => convertRecord(JSON.stringify({ ...g, result: { ...g.result, reason: 'concession' } }))).toThrow();
        g.result!.finalState.zobristHash = 'different';
        expect(() => convertRecord(JSON.stringify(g))).toThrow();
        g.moves[0].color = 'yellow';
        expect(() => convertRecord(JSON.stringify(g))).toThrow(/actor/);
    });
});
