# `@finity/parsers` — Board Game Arena Log & Pattern Parsers

`@finity/parsers` converts raw Board Game Arena (BGA) game logs and scraped HTML path patterns into engine-faithful `GameRecord` v1 JSON files. It also acts as the repository's strongest empirical regression harness for `@finity/engine`, validating orphan removals and victory detection move-for-move against real human games.

## Pipeline Flow

```text
data/path_patterns.txt ──► path-pattern-parser.ts ──► Map<gameId, ArrowColor[]>
                                                              │
data/logs/<id>.txt     ──► game-log-parser.ts     ──► ParsedGame
                                                              │
                                                              ▼
                                     strict-replay.ts (from tools/selfplay)
                                     + replay-validator.ts
                                                              │
                                                              ▼
                                       record-builder.ts ──► data/records/<id>.json
```

## Module Breakdown

| File | Responsibility |
| :--- | :--- |
| `path-pattern-parser.ts` | Parses BGA HTML token lines (`class="token pathWhiteSide"` / `pathBlackSide`) into ordered 8-cone `ArrowColor[]` arrays keyed by `gameId`. |
| `game-log-parser.ts` | Parses BGA text logs into a log-ordered `ParsedGame`: player order, discriminated `ParsedAction` entries with resolved slot IDs, orphan-removal annotations attached to their triggering move, and the logged winner. Provides `toMoveAction()` to resolve board-dependent actions at replay time. |
| `record-builder.ts` | Replays a `ParsedGame` + pattern through `@finity/engine` (`createGame` / `applyMove`) to emit a lossless `GameRecord` v1 object whose `moves` reproduce the validated final state. |
| `replay-validator.ts` | Asserts that replaying a parsed game reproduces every logged orphan count (`clearOrphans`) and the exact logged winner (`hasFullPath`). |
| `build-records.ts` | CLI batch driver that joins a logs directory and patterns file by `<gameId>`, runs strict replay + validation, prints a `BuildSummary` (`matched`, `validated`, `invalid`), and writes `<outDir>/<id>.json`. |
| `replay-validator.test.ts` | Automated tests verifying parser and replay fidelity. |

## Usage

Build and validate all matched BGA records from the repository root:

```bash
npx tsx tools/parsers/build-records.ts data/logs data/path_patterns.txt data/records
```

Run tests and typechecking:

```bash
npm run test:parsers
npm run typecheck --workspace=tools/parsers
```

*(Note: `tools/parsers/package.json` also lists `parse:bga` and `parse:paths` scripts pointing to `src/...`; because the files live directly at `tools/parsers/*.ts`, invoke `build-records.ts` with `npx tsx` as shown above.)*
