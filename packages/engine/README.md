# `@finity/engine` — Core Finity Game Engine

`@finity/engine` is the pure, deterministic rules engine for Finity. It has **zero runtime dependencies**, no browser/DOM code, and no ambient randomness (`Math.random` is never used internally). Every state object is a plain JSON-serializable structure—no classes, no `Map`/`Set` instances, no `bigint` fields—so states can be `structuredClone`d inside AI search, sent across Web Worker `postMessage` boundaries, and serialized directly into `GameRecord` JSON files.

## Design Principles

- **Immutable transitions:** `applyMove(state, move)` always returns a brand-new `FinityGameState` without mutating its input.
- **Deterministic execution:** Zobrist keys are generated once at module load from a fixed `splitmix64` seed, ensuring identical hashes across Node.js, browsers, and Web Workers.
- **Single public entry point:** All consumers import exclusively from `packages/engine/src/index.ts`.

## Board Topology & Naming Systems (`topology.ts`)

The Finity board consists of up to **13 hexagonal stations** and **72 directional bridge/blocker slots** (each adjacent station pair shares multiple channels). Stations are represented in three interchangeable naming systems:

| System | Example | Role |
| :--- | :--- | :--- |
| **Compass (`StationName`)** | `'C'`, `'N'`, `'NE'`, `'SE'`, `'S'`, `'SW'`, `'NW'`, `'W'`, `'E'`, `'FNW'`, `'FNE'`, `'FSE'`, `'FSW'` | Human-facing primary identifier (`W`/`E` are 2-player outer stations; `FNW`/`FNE`/`FSE`/`FSW` are 4-player outer stations) |
| **Coordinate (`StationCoord`)** | `'0,0'`, `'-1,0'`, `'1,1'` | Axial grid math for adjacency and geometry |
| **Numeric (`StationNumber`)** | `0..12` (`0` = center, `1..6` = inner ring CW, `7..12` = outer ring CW) | Compact indexing for Zobrist hashing and ML feature tensors |

## Module Breakdown

| File | Responsibility |
| :--- | :--- |
| `index.ts` | Public barrel export for all types, topology tables, rule functions, and analyzers. |
| `types.ts` | Plain JSON-serializable interfaces: `GameConfig`, `FinityGameState`, `BoardState`, `StationState`, `SlotState`, `MoveAction`, `RecordedMove`, `GameRecord`, `GameResult`, and type guards (`isArrow`, `isRing`, `isBlocker`, `isBasePost`). |
| `topology.ts` | Static, immutable board graph: bidirectional station-name maps, `STATION_SLOTS`, `SLOT_TO_STATIONS`, slot neighbors, and slot interference tables. |
| `pattern.ts` | Generation and validation of the 8-symbol black/white (`'b' | 'w'`) target path pattern. |
| `engine.ts` | Core state lifecycle: `createGame()`, `applyMove()`, turn progression, ring/bridge/blocker/base-post placement & removal, orphan clearing (`clearOrphans`), victory detection (`hasFullPath`), and draw/repetition handling. |
| `possible-moves.ts` | Complete legal move generator (`legalMoves(state, color)`), enforcing piece limits, slot occupancy, non-redundant bridges, ring reachability, first-move restrictions, no-undo, and anti-kingmaker constraints. |
| `path-analyzer.ts` | Exhaustive finite-state-machine path analysis over the active bridge network using 3×32-bit slot bitsets. Computes full 9-station paths (base post + 8 steps to `C`), partial supported paths, reachable stations, longest crossings, and `orphanExposure` (which rings collapse if a single bridge is cut). |
| `layered.ts` | Fast 9-layer shortest-path planner (`layeredPlan`) over `(station, step 0..8)` estimating minimum moves to complete a path (0 for existing matching arrow, 1 for reversal or open slot, 2 for wrong-color replacement, +1 per needed station ring). |
| `race.ts` | Exact **race distance** (`raceDistance`) over precomputed 8-step route templates (492–622 walks per start station on the 2-player board). Unlike `layered.ts`, it prices one ring per *visit* (matching the exact rules) and also prices every legal base-post relocation. Verified so `distance === 0` coincides with `hasFullPath` across the BGA corpus. |
| `no-undo.ts` | Enforces Finity's no-undo rule using board-only Zobrist hashing (`boardHash`) plus a fast slot/station prefilter so players cannot immediately revert the board to its prior state. |
| `kingmaker.ts` | Enforces the official 3- and 4-player **anti-kingmaker rule**: if a player's longest partial path lags more than 2 crossings behind at least 2 opponents, their bridge placements, reversals, and blocker placements are restricted to slots adjacent to their own markers. |
| `evaluation.ts` | Pure static position-scoring helpers (offense metrics such as `longestBridgePath`, reach, and station control, plus defensive `orphanVulnerability`) used as building blocks by search agents. |
| `zobrist.ts` | Deterministic 64-bit Zobrist position hashing (788 keys: 288 arrow keys, 156 ring keys, 288 blocker keys, 52 base-post keys, 4 side-to-move keys), stored as a hex string on `FinityGameState.zobristHash`. |

## Typical Usage

```ts
import { createGame, legalMoves, applyMove, currentPlayer, isGameOver } from '@finity/engine';

let state = createGame(
  { playerColors: ['cyan', 'yellow'], boardSize: 2 },
  ['b', 'w', 'b', 'w', 'b', 'w', 'b', 'w']
);

while (!isGameOver(state)) {
  const moves = legalMoves(state, currentPlayer(state));
  state = applyMove(state, moves[0]);
}
```

## Testing & Verification

```bash
npm run test:engine
npm run typecheck --workspace=packages/engine
```

Tests under `packages/engine/tests/` cover core rules (`engine.test.ts`, `engine_branches.test.ts`), multiplayer smoke runs (`multiplayer_smoke.test.ts`), legal move generation (`possible_moves.test.ts`), path analysis (`path_analyzer.test.ts`), exact race distance (`race.test.ts`), no-undo (`no_undo.test.ts`), repetition (`repetition.test.ts`), and board topology (`topology.test.ts`).
