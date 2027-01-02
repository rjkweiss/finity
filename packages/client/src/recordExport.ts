/**
 * @file Download a game record in the browser using the recorder's JSON and filename conventions.
 */

import type { GameRecord } from '@finity/engine';
import { recordFileName, recordToJson } from '@finity/recorder';

/**
 * Create a temporary object URL, trigger a JSON download and release the URL.
 *
 * @param record - Completed or in-progress game snapshot.
 * @returns No value.
 */
export function downloadGameRecord(record: GameRecord): void {
    const blob = new Blob([recordToJson(record)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = recordFileName(record);
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}
