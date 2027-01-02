/**
 * @file Expose the DOM-free game recorder, agent metadata helpers and JSON import and export
 * functions.
 */

export { GameRecorder, agentInfoFrom, agentInfoMap } from './recorder';
export type { GameRecorderOptions, SeatMap } from './recorder';
export { recordToJson, recordFileName, parseGameRecord } from './serialization';
