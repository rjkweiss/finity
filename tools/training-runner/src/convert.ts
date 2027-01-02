/**
 * @file Verify complete standard browser games and convert them to compact, player-name-free
 * training episodes.
 */

import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';
import { applyMove, currentPlayer, DEFAULT_REPETITION_LIMIT, legalMoves } from '@finity/engine';
import { parseGameRecord } from '@finity/recorder';
import { outcome, start, type Episode } from './records';

/**
 * Check seat order, legal moves and final state before retaining the trajectory through first place.
 *
 * @param text - Serialized version 1 game record.
 * @param imitate - Mark all seats as imitation targets when true, default false.
 * @returns Episode of legal indices with the verified first-place or draw result.
 * @throws If the record is incomplete, nonstandard, illegal or inconsistent with replay.
 */
export function convertRecord(text: string, imitate = false): Episode {
    const { initialState: initial, config, moves, pathPattern, result } = parseGameRecord(text);
    assert(result && ['path_complete', 'forced_draw'].includes(result.reason), 'Need an engine finish or draw');
    const size = config.boardSize;
    const pattern = pathPattern.join('');
    let s = start(size, pattern);
    assert.deepEqual(config, initial.config);
    assert.deepEqual(config.playerColors, s.config.playerColors, 'Only standard seat order is supported');
    assert.equal(config.repetitionLimit ?? DEFAULT_REPETITION_LIMIT, DEFAULT_REPETITION_LIMIT);
    assert.deepEqual(pathPattern, initial.pathPattern);
    assert.deepEqual(initial.board, s.board);
    assert.equal(initial.zobristHash, s.zobristHash);
    assert.equal(initial.turnIndex, 0);
    assert(!initial.moveHistory.length && !initial.winners.length && !initial.defaulted.length);
    assert.equal(initial.turnsSinceRingChange, 0);
    assert.equal(initial.playStatus, 'playing');
    assert.deepEqual(initial.positionCounts, s.positionCounts);
    const indices: number[] = [];
    let episode: Episode | undefined;
    for (const [i, recorded] of moves.entries()) {
        assert(s.playStatus === 'playing' && recorded.color === currentPlayer(s), 'Unexpected actor at ply ' + i);
        assert.equal(recorded.moveIndex, i, 'Wrong move index at ply ' + i);
        const legal = legalMoves(s);
        const index = legal.findIndex(move => isDeepStrictEqual(move, recorded.move));
        assert(index >= 0, 'No exact legal action at ply ' + i);
        s = applyMove(s, legal[index]);
        if (!episode) {
            indices.push(index);
            if (s.winners.length || s.playStatus === 'over') {
                episode = { size, pattern, indices, ...outcome(s), source: 'import', policy: config.playerColors.map(() => imitate) };
            }
        }
    }
    assert(episode && s.playStatus === 'over', 'Incomplete trajectory');
    assert(episode.reason === 'finish' || episode.reason === 'forced_draw');
    assert.equal(s.endReason, result.reason);
    assert.equal(result.totalMoves, moves.length);
    assert.deepEqual(s.winners, result.winners);
    assert.equal(s.zobristHash, result.finalState.zobristHash);
    assert.deepEqual(s.board, result.finalState.board);
    return episode;
}
