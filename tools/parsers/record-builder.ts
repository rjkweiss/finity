/**
 * @file Reconstruct a versioned game record with source identifiers, player metadata and recorded
 * deviations.
 */

import type {
    ArrowColor,
    MoveAction,
    PlayerColor,
    GameRecord,
    RecordedMove,
    GameResult,
    AgentInfo,
    GameConfig,
} from '@finity/engine';
import { createGame, applyMove } from '@finity/engine';
import { toMoveAction, type ParsedGame } from './game-log-parser';

export interface ToGameRecordOptions {
    gameId: string;
    /** Defaults to ['cyan','yellow']; first mover maps to index 0 (N start). */
    playerColors?: PlayerColor[];
    source?: string;
    /** Engine moves from strictReplay (blocker identity resolved). Falls back to toMoveAction. */
    resolved?: MoveAction[];
    /** Moves BGA accepted that the printed rules forbid (from strictReplay). */
    deviations?: { moveNumber: number; rule: string }[];
}

/**
 * Apply resolved or translated moves and assemble a replayable record.
 *
 * @param game - Parsed game log.
 * @param pattern - Eight indicators for this game.
 * @param opts - Game ID, optional seat order, resolved actions and replay deviations.
 * @returns Game record retaining player names and any known result. Review metadata before sharing.
 */
export function toGameRecord(
    game: ParsedGame,
    pattern: ArrowColor[],
    opts: ToGameRecordOptions,
): GameRecord {
    const playerColors = opts.playerColors ?? ['cyan', 'yellow'];
    const boardSize = playerColors.length as 2 | 3 | 4;
    const config: GameConfig = { playerColors, boardSize };

    const colorOf = new Map<string, PlayerColor>();
    game.players.forEach((p, i) => colorOf.set(p, playerColors[i]));

    const initialState = createGame(config, pattern);
    let state = initialState;

    const moves: RecordedMove[] = [];
    for (let i = 0; i < game.moves.length; i++) {
        const pm = game.moves[i];
        const color = colorOf.get(pm.player)!;
        const move = opts.resolved?.[i] ?? toMoveAction(pm.action, color, state);
        moves.push({ move, color, timestamp: pm.timestamp ?? 0, moveIndex: i });
        state = applyMove(state, move); // immutable: initialState stays untouched
    }
    const finalState = state;

    const agents = {} as Record<PlayerColor, AgentInfo>;
    game.players.forEach((p, i) => {
        agents[playerColors[i]] = { id: `bga:${p}`, type: 'human-remote', label: p, author: p };
    });

    const stamps = game.moves
        .map(m => m.timestamp)
        .filter((t): t is number => typeof t === 'number' && t > 0);
    const firstTs = stamps.length ? stamps[0] : Date.now();
    const lastTs = stamps.length ? stamps[stamps.length - 1] : firstTs;
    // A winner line is not always a completed path: There are concessions. The final board
    // of those is not a win, so we should say so
    const winnerColor = game.winner ? colorOf.get(game.winner) : undefined;
    const result: GameResult | null = game.ending === 'unfinished' || game.ending === 'abandoned'
        ? null
        : {
            winners: game.ending === 'forced_draw' ? [] : winnerColor ? [winnerColor] : [],
            reason: game.ending,
            finalState,
            totalMoves: moves.length,
            durationMs: Math.max(0, lastTs - firstTs)
        };

    return {
        version: 1,
        gameId: opts.gameId,
        timestamp: firstTs,
        config,
        pathPattern: pattern,
        initialState,
        agents,
        moves,
        result,
        metadata: {
            source: opts.source ?? 'bga',
            players: game.players,
            winnerName: game.winner,
            ending: game.ending,
            deviations: opts.deviations ?? []
        },
    };
}
