import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { applyMove, createGame, currentPlayer, legalMoves } from '@finity/engine';
import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { parseGameLog, type ParsedAction } from '../../parsers/game-log-parser';
import { parsePathPatterns } from '../../parsers/path-pattern-parser';

const data = fileURLToPath(new URL('../../../data/', import.meta.url));
const colors: PlayerColor[] = ['cyan', 'yellow'];
export interface Replay {
    id: string;
    tony: PlayerColor;
    turns: { state: FinityGameState; move: MoveAction }[];
    end: FinityGameState;
    winner?: PlayerColor;
}

function matches(action: ParsedAction, m: MoveAction): boolean {
    const a = m.pieceToAdd;
    const r = m.pieceToRemove;
    switch (action.kind) {
        case 'place-ring': return a?.type === 'ring' && m.station === action.station && a.size === action.size;
        case 'move-base-post': return a?.type === 'basePost' && a.toStation === action.station;
        case 'move-blocker': return a?.type === 'blocker' && a.slotId === action.slotId;
        case 'place-arrow': return m.type === 'place' && a?.type === 'arrow' && a.slotId === action.slotId
            && a.color === action.color && a.fromStation === action.from && a.toStation === action.to;
        case 'reverse-arrow': return m.type === 'replace' && r?.type === 'arrow' && r.slotId === action.slotId
            && r.color === action.color;
        case 'remove-arrow': return m.type === 'remove' && r?.type === 'arrow' && r.slotId === action.slotId
            && r.color === action.color && r.fromStation === action.from && r.toStation === action.to;
        case 'remove-blocker': return m.type === 'remove' && r?.type === 'blocker' && r.slotId === action.slotId;
    }
}

// BGA gives only the blocker's destination. Find one legal source assignment
// consistent with the entire game. Never feed a guessed or illegal move to search.
export function readGames(only?: string) {
    const patterns = parsePathPatterns(readFileSync(data + 'path_patterns.txt', 'utf8'));
    const accepted: Replay[] = [];
    const rejected: { id: string; ply: number; reason: string }[] = [];
    for (const file of readdirSync(data + 'logs').sort()) {
        const id = file.split('.')[0];
        if (only && only !== id) continue;
        const pattern = patterns.get(id);
        if (!pattern) continue;
        const game = parseGameLog(readFileSync(data + 'logs/' + file, 'utf8'));
        const seat = game.players.indexOf('tony1021');
        if (seat === -1 || game.players.length !== 2) continue;
        const tony = colors[seat];
        const winner = game.winner ? colors[game.players.indexOf(game.winner)] : undefined;
        const turns: Replay['turns'] = [];
        let farthest = 0;
        let reason = '';
        const replay = (state: FinityGameState, ply: number): FinityGameState | undefined => {
            const event = game.moves[ply];
            if (ply >= farthest) {
                farthest = ply;
                reason = !event ? 'winner mismatch' : state.playStatus === 'over'
                    ? state.endReason ?? 'over' : event.action.kind;
            }
            if (!event) return winner && state.winners[0] !== winner ? undefined : state;
            if (state.playStatus !== 'playing' || currentPlayer(state) !== colors[game.players.indexOf(event.player)]) {
                return;
            }
            for (const move of legalMoves(state)) {
                if (!matches(event.action, move)) continue;
                turns.push({ state, move });
                const end = replay(applyMove(state, move), ply + 1);
                if (end) return end;
                turns.pop();
            }
        };
        const end = replay(createGame({ boardSize: 2, playerColors: colors }, pattern), 0);
        if (end) accepted.push({ id, tony, winner, turns, end });
        else rejected.push({ id, ply: farthest + 1, reason });
    }
    return { accepted, rejected };
}
