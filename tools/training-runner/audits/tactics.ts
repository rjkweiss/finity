/**
 * @file Audit immediate Hard wins and short defensive alternatives on the accepted historical duel
 * positions.
 */

import { applyMove, currentPlayer, legalMoves, ringCount } from '@finity/engine';
import type { FinityGameState, MoveAction } from '@finity/engine';
import { hardSearch } from '@finity/agents';
import { readGames } from './history';

/**
 * Apply a move and exclude repetition before checking first place.
 *
 * @param s - Pre-move state.
 * @param m - Legal action to try.
 * @returns True if the acting seat wins with this action.
 */
function win(s: FinityGameState, m: MoveAction) {
    const after = applyMove(s, m);
    return after.endReason !== 'repetition' && after.winners[0] === currentPlayer(s);
}

/**
 * Screen for sufficient rings and test legal finishes.
 *
 * @param s - Duel state to check.
 * @returns First immediate win or undefined if none is found.
 */
function immediate(s: FinityGameState) {
    if (s.playStatus !== 'playing' || ringCount(s, currentPlayer(s)) < 7) return;
    return legalMoves(s).find(m => win(s, m));
}

/**
 * Look for a loss on this move or the opponent's next action.
 *
 * @param s - Current duel state.
 * @param m - Legal candidate move.
 * @returns True when the move avoids a void and immediate defeat.
 */
function safe(s: FinityGameState, m: MoveAction) {
    const after = applyMove(s, m);
    if (after.endReason === 'repetition') return false;
    if (after.winners.length) return after.winners[0] === currentPlayer(s);
    return !immediate(after);
}

const { accepted, rejected } = readGames();
const tactical = {
    games: accepted.length, turnsChecked: 0, candidatePositions: 0, winsAvailable: 0, winsTakenByAgent: 0,
    tonyToPlay: 0, wonByHistoricalMove: 0, otherHistoricalChoiceByTony: 0,
    kinds: {} as Record<string, number>, failed: [] as string[],
};
const defenses = { penultimate: 0, avoidable: 0, found: 0, failed: [] as string[] };
for (const g of accepted) {
    for (const { state, move } of g.turns) {
        tactical.turnsChecked++;
        if (ringCount(state, currentPlayer(state)) < 7) continue;
        tactical.candidatePositions++;
        if (!immediate(state)) continue;
        tactical.winsAvailable++;
        const tony = currentPlayer(state) === g.tony;
        if (tony) tactical.tonyToPlay++;
        if (win(state, move)) tactical.wonByHistoricalMove++;
        else if (tony) tactical.otherHistoricalChoiceByTony++;
        const result = hardSearch(state, { maxNodes: 1 });
        const kind = result.move.type + '-' + result.move.pieceToAdd?.type;
        tactical.kinds[kind] = (tactical.kinds[kind] ?? 0) + 1;
        if (win(state, result.move)) tactical.winsTakenByAgent++;
        else tactical.failed.push(g.id + '/' + (state.moveHistory.length + 1));
    }
    // The penultimate decision. Could the mover avoid losing on this action
    // and the next one? This says nothing about the eventual game result.
    if (!g.winner || g.turns.length < 2) continue;
    const state = g.turns.at(-2)!.state;
    defenses.penultimate++;
    const selected = hardSearch(state, { maxNodes: 240 }).move;
    if (safe(state, selected)) {
        defenses.avoidable++;
        defenses.found++;
    } else if (legalMoves(state).some(m => safe(state, m))) {
        defenses.avoidable++;
        defenses.failed.push(g.id);
    }
}
console.log(JSON.stringify({ rejected, tactical, defenses }, null, 2));
if (tactical.failed.length || defenses.failed.length) process.exitCode = 1;
