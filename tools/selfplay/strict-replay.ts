/**
 * @file Backtrack over ambiguous historical blocker origins and check each move against engine
 * legality with a recorded archive exception.
 */

import type { ArrowColor, FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { applyMove, createGame, currentPlayer, legalMoves } from '@finity/engine';
import { toMoveAction, type ParsedAction, type ParsedGame } from '../parsers/game-log-parser';

/** Search guard: only blocker moves branch, so real games stay far below this. */
const MAX_NODES = 20_000;

/**
 * Canonicalize an action for membership checks.
 *
 * @param m - Candidate or legal engine action.
 * @returns Comparable move identifier.
 */
export function moveKey(m: MoveAction): string {
    const add = m.pieceToAdd;
    const rem = m.pieceToRemove;
    if (m.type === 'remove') return rem?.type === 'arrow' ? `ar:${rem.slotId}` : `br:${rem?.slotId}`;
    if (!add) return '?';
    switch (add.type) {
        case 'ring': return `ring:${m.station}`;
        case 'basePost': return `bp:${add.toStation}`;
        case 'blocker': return `bm:${add.slotId}`;
        case 'arrow':
            return m.type === 'replace'
                ? `rev:${add.slotId}`
                : `pl:${add.slotId}:${add.color}:${add.fromStation}`;
    }
}

/**
 * Recognize the archive's immediate same-color replacement after a ring change.
 *
 * @param state - State after the preceding removal.
 * @param m - Proposed arrow placement.
 * @returns True for the replacement exception recorded by this replay tool.
 */
function isOrphanedReplacement(state: FinityGameState, m: MoveAction): boolean {
    const last = state.moveHistory[state.moveHistory.length - 1]?.move;
    const add = m.pieceToAdd;
    const removed = last?.pieceToRemove;
    return (
        m.type === 'place' &&
        add?.type === 'arrow' &&
        last?.type === 'remove' &&
        removed?.type === 'arrow' &&
        removed.slotId === add.slotId &&
        removed.color === add.color &&
        state.turnsSinceRingChange === 0
    );
}

/**
 * Check slot occupancy before the full legal-move lookup.
 *
 * @param state - State before the action.
 * @param m - Proposed replay move.
 * @returns Conflict description or null when the slot checks pass.
 */
export function strictViolation(state: FinityGameState, m: MoveAction): string | null {
    const slots = state.board.slots;
    const add = m.pieceToAdd;
    const rem = m.pieceToRemove;

    if (m.type === 'place' && add?.type === 'arrow' && slots[add.slotId].contains) {
        return `slot ${add.slotId} already holds a ${slots[add.slotId].contains!.type}`;
    }
    if (m.type === 'replace' && add?.type === 'blocker' && slots[add.slotId].contains) {
        return `blocker destination ${add.slotId} already holds a ${slots[add.slotId].contains!.type}`;
    }
    if (m.type === 'remove' && rem && slots[rem.slotId].contains?.type !== rem.type) {
        return `no ${rem.type} in slot ${rem.slotId} to remove`;
    }
    if (m.type === 'replace' && add?.type === 'arrow' && slots[add.slotId].contains?.type !== 'arrow') {
        return `no arrow in slot ${add.slotId} to reverse`;
    }
    return null;
}

/**
 * A human move BGA accepted that the printed rulebook forbids. The engine keeps
 * the printed rule; the replay accepts the move and flags it here.
 */
export interface BgaDeviation {
    moveIndex: number;
    moveNumber: number;
    rule: 'replacement-after-orphaning-removal';
}

export interface StrictFailure {
    /** Index into game.moves of the deepest move any branch reached. */
    moveIndex: number;
    moveNumber: number;
    kind: ParsedAction['kind'];
    reason: string;
}

export interface StrictReplay {
    ok: boolean;
    /** One engine MoveAction per parsed move; empty unless ok. */
    moves: MoveAction[];
    /** Moves accepted although legalMoves would not offer them (empty unless ok). */
    deviations: BgaDeviation[];
    failure?: StrictFailure;
}

/**
 * Search for a consistent sequence, recording the replacement-after-orphaning exception.
 *
 * @param game - Parsed historical duel.
 * @param pattern - Eight colors from its pattern dump.
 * @param playerColors - Seat colors in first-move order, default cyan and yellow.
 * @returns Resolved actions and deviations on success, or the furthest recorded failure.
 */
export function strictReplay(
    game: ParsedGame,
    pattern: ArrowColor[],
    playerColors: [PlayerColor, PlayerColor] = ['cyan', 'yellow'],
): StrictReplay {
    const colorOf = new Map<string, PlayerColor>();
    game.players.forEach((p, i) => colorOf.set(p, playerColors[i]));

    const path: MoveAction[] = [];
    const deviations: BgaDeviation[] = [];
    let nodes = 0;
    let failure: StrictFailure | undefined;

    /**
     * Remember the failure at the latest reached action.
     *
     * @param i - Zero-based move index.
     * @param reason - Explanation of the failed replay step.
     * @returns No value.
     */
    const note = (i: number, reason: string): void => {
        if (failure && i < failure.moveIndex) return;
        const pm = game.moves[i];
        failure = { moveIndex: i, moveNumber: pm.moveNumber, kind: pm.action.kind, reason };
    };

    /**
     * Enumerate possible source blockers or translate an unambiguous instruction.
     *
     * @param action - Parsed log action.
     * @param color - Acting seat.
     * @param s - Position before the action.
     * @returns Plausible move objects to check for legality.
     */
    const candidates = (action: ParsedAction, color: PlayerColor, s: FinityGameState): MoveAction[] => {
        if (action.kind !== 'move-blocker') return [toMoveAction(action, color, s)];
        const own = s.board.slots.flatMap((sl) =>
            sl.contains?.type === 'blocker' && sl.contains.color === color ? [sl.contains] : []);
        return own.map((b) => ({
            type: 'replace' as const,
            pieceToRemove: b,
            pieceToAdd: { type: 'blocker' as const, color, slotId: action.slotId },
        }));
    };

    /**
     * Try legal reconstructions recursively, rolling back actions and deviations on failure.
     *
     * @param i - Next log move index.
     * @param s - Position after the accepted prefix.
     * @returns True when a complete path has been retained.
     */
    const walk = (i: number, s: FinityGameState): boolean => {
        if (i === game.moves.length) return true;
        if (++nodes > MAX_NODES) { note(i, 'search limit reached'); return false; }

        const pm = game.moves[i];
        const color = colorOf.get(pm.player)!;
        if (currentPlayer(s) !== color) { note(i, `not ${pm.player}'s turn`); return false; }

        const cands = candidates(pm.action, color, s);
        if (cands.length === 0) { note(i, `${color} has no blocker to move`); return false; }

        const legal = new Set(legalMoves(s, color).map(moveKey));
        for (const m of cands) {
            const violation = strictViolation(s, m);
            if (violation) { note(i, violation); continue; }
            const offered = legal.has(moveKey(m));
            const deviates = !offered && isOrphanedReplacement(s, m);
            if (!offered && !deviates) { note(i, `not a legal move (${moveKey(m)})`); continue; }
            path.push(m);
            if (deviates) deviations.push({ moveIndex: i, moveNumber: pm.moveNumber, rule: 'replacement-after-orphaning-removal' });
            if (walk(i + 1, applyMove(s, m))) return true;
            if (deviates) deviations.pop();
            path.pop();
        }
        return false;
    };

    const ok = walk(0, createGame({ playerColors, boardSize: 2 }, pattern));
    return ok ? { ok, moves: path.slice(), deviations: deviations.slice() } : { ok, moves: [], deviations: [], failure };
}
