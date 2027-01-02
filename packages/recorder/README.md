# `@finity/recorder` — Game Recording & Serialization

`@finity/recorder` captures Finity games as engine-faithful `GameRecord` JSON objects. It has **no React or DOM dependencies** (depending only on `@finity/engine`), so the exact same recorder works inside the browser playground, Web Workers, and headless Node.js tournament runners.

Crucially, `@finity/recorder` emits the **exact same `GameRecord` v1 format** as `tools/parsers/record-builder.ts`. Games played live in the browser, generated via self-play, or parsed from Board Game Arena logs all flow into one unified corpus and can be loaded interchangeably in the Replay tab or ML pipelines.

## Module Breakdown

| File | Exports | Purpose |
| :--- | :--- | :--- |
| `src/index.ts` | Barrel export | Re-exports `GameRecorder`, `agentInfoFrom`, `agentInfoMap`, `recordToJson`, `recordFileName`, `parseGameRecord`, and option types. |
| `src/recorder.ts` | `GameRecorder`, `agentInfoFrom`, `agentInfoMap`, `GameRecorderOptions`, `SeatMap` | Stateful recorder driven by `GameOrchestrator` or headless runners. |
| `src/serialization.ts` | `recordToJson`, `recordFileName`, `parseGameRecord` | Lossless JSON serialization, timestamped filename generation (`finity-YYYYMMDD-HHMM-<id8>.json`), and structural validation on import. |

## Recorder Lifecycle

```ts
import { GameRecorder, agentInfoMap, recordToJson } from '@finity/recorder';

const recorder = new GameRecorder({ agents: agentInfoMap(seatMap) });

recorder.begin(initialState);                    // Start (or reset) a game record
recorder.recordMove(move, nextState, metadata);  // Append each applied move
recorder.finalize(result);                       // Attach terminal GameResult

const snapshot = recorder.toRecord();            // Safe at ANY point (result is null mid-game)
const json = recordToJson(snapshot);             // Pretty-printed JSON string
```

- **Mid-game snapshots:** Calling `toRecord()` before `finalize()` produces a valid `GameRecord` with `result: null`, allowing in-progress games to be exported or inspected in `ReplayView`.
- **Browser download helper:** DOM-dependent file downloading (`Blob` + `<a download>`) is intentionally kept out of this package and lives in `packages/client/src/recordExport.ts`.

## `GameRecord` Validation (`parseGameRecord`)

When importing a `.json` file (e.g., via drag-and-drop or file picker in the Replay tab, or during ML dataset conversion in `tools/training-runner/src/convert.ts`), `parseGameRecord(text)` validates:

- Valid JSON object with `version === 1`
- Non-empty string `gameId` and numeric `timestamp`
- Non-empty `pathPattern` array
- Required structural fields (`config`, `initialState`, `moves`, etc.)

Any malformed or incompatible record throws a descriptive `Error` before replay begins.

## Testing

```bash
npm run test:recorder
npm run typecheck --workspace=packages/recorder
```
