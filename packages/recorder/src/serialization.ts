/**
 * @file Serialize version 1 game records, derive local download names and check the structure of
 * imported JSON.
 */

import type { GameRecord } from '@finity/engine';

/**
 * Pretty-print a replay for file export.
 *
 * @param record - Game record with JSON-compatible metadata.
 * @returns Two-space indented JSON text.
 */
export function recordToJson(record: GameRecord): string {
    return JSON.stringify(record, null, 2);
}

/**
 * Build a local-time download name with a short game ID.
 *
 * @param record - Recording with a start timestamp and game ID.
 * @returns A finity-prefixed JSON filename with date, hour, minute and the first eight ID characters.
 */
export function recordFileName(record: GameRecord): string {
    const d = new Date(record.timestamp);

    /**
     * Format a date or time component.
     *
     * @param n - Local calendar or clock component.
     * @returns Decimal digits padded to at least two places.
     */
    const pad = (n: number) => String(n).padStart(2, '0');
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
    return `finity-${stamp}-${record.gameId.slice(0, 8)}.json`;
}

/**
 * Parse a version 1 replay and check its outer fields without validating move legality.
 *
 * @param text - JSON text from the selected record.
 * @returns Parsed record for further validation or trusted replay.
 * @throws If the JSON, version, initial board, move entries or required metadata fail structural
 *   checks.
 */
export function parseGameRecord(text: string): GameRecord {
    let raw: unknown;
    try {
        raw = JSON.parse(text);
    } catch {
        throw new Error('Not valid JSON');
    }
    if (typeof raw !== 'object' || raw === null) throw new Error('Not a JSON object');
    const r = raw as Record<string, unknown>;

    if (r.version !== 1) throw new Error(`Unsupported record version: ${String(r.version)}`);
    if (typeof r.gameId !== 'string' || r.gameId.length === 0) throw new Error('Missing gameId');
    if (typeof r.timestamp !== 'number') throw new Error('Missing timestamp');
    if (!Array.isArray(r.pathPattern) || r.pathPattern.length === 0) throw new Error('Missing pathPattern');

    const init = r.initialState as Record<string, unknown> | undefined;
    if (!init || typeof init !== 'object') throw new Error('Missing initialState');
    if (typeof init.zobristHash !== 'string') throw new Error('initialState missing zobristHash');
    if (!init.board || typeof init.board !== 'object') throw new Error('initialState missing board');

    if (!Array.isArray(r.moves)) throw new Error('Missing moves array');
    for (let i = 0; i < r.moves.length; i++) {
        const m = r.moves[i] as Record<string, unknown>;
        if (!m || typeof m !== 'object' || !m.move || typeof m.color !== 'string') {
            throw new Error(`Malformed move at index ${i}`);
        }
    }

    if (!r.agents || typeof r.agents !== 'object') throw new Error('Missing agents map');
    if (!r.config || typeof r.config !== 'object') throw new Error('Missing config');

    return raw as GameRecord;
}
