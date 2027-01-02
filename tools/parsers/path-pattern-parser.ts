/** @file Extract ordered indicator colors from the historical HTML token dump. */

import type { ArrowColor } from '@finity/engine';

const GAME_ID_RE = /^\d{6,}$/;
const TOKEN_RE = /class="token path(White|Black)Side"/g;

/**
 * Read recognized color tokens in document order.
 *
 * @param html - One HTML token line.
 * @returns Black and white indicators in occurrence order, with no length check.
 */
export function parsePatternLine(html: string): ArrowColor[] {
    return [...html.matchAll(TOKEN_RE)].map(m => (m[1] === 'White' ? 'w' : 'b'));
}

/**
 * Associate each game ID with its following token line.
 *
 * @param text - Full pattern dump including ID lines.
 * @returns Insertion-ordered map of game IDs to parsed color sequences.
 */
export function parsePathPatterns(text: string): Map<string, ArrowColor[]> {
    const out = new Map<string, ArrowColor[]>();
    let gameId: string | null = null;

    for (const raw of text.split('\n')) {
        const line = raw.trim();
        if (!line || line.startsWith('#')) continue;

        if (GAME_ID_RE.test(line)) {
            gameId = line;
            continue;
        }
        if (gameId && line.includes('class="token path')) {
            out.set(gameId, parsePatternLine(line));
            gameId = null;
        }
    }
    return out;
}
