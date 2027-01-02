# `@finity/agents` — AI & Human Player Agents

`@finity/agents` implements every player type in Finity—local humans, scripted/random baselines, classical heuristic search (Minimax & MCTS), the deployed **relational Graph Neural Network (`HardAgent`)**, an experimental **PPO MLP policy (`LearnedAgent`)**, and the read-only **position inspector (`inspectPosition`)** that powers the browser playground's Agents tab.

All AI inference runs in **pure TypeScript** with zero external ML runtimes (no ONNX, no WebAssembly), making every agent portable across Node.js, browsers, and Web Workers.

## Unified Agent Contract (`interface.ts`)

Every agent implements the same asynchronous `PlayerAgent` interface:

```ts
move(color: PlayerColor, state: FinityGameState, ctx: MoveContext): Promise<MoveAction>
```

Passing a `MoveContext` object (carrying an `AbortSignal` and turn metadata) guarantees uniform cancellation, timeout handling (`MoveAbortedError`, `MoveTimeoutError`), and legality enforcement (`IllegalMoveError`) across humans, search workers, and headless benchmarks.

## Built-in Difficulty Wiring (`ai-builtin.ts`)

`createBuiltinAgent(difficulty, playerCount, seed)` maps the three UI difficulty levels to concrete search configurations:

| Difficulty | 2-Player Implementation | 3- & 4-Player Implementation |
| :--- | :--- | :--- |
| **`easy`** | `MinimaxAgent` (`timeMs: 300`, `maxDepth: 1`, extensions/openingReply/baseSetups disabled) | `MCTSAgent` (`timeMs: 300`, `iterations: 24`, `rolloutPlies: 0`, openingStations disabled) |
| **`medium`** | `MinimaxAgent` (`timeMs: DEFAULT_SEARCH_MS`, iterative deepening, alpha-beta, handcrafted heuristic) | `MCTSAgent` (`timeMs: DEFAULT_SEARCH_MS`, multi-seat PUCT with heuristic rollouts) |
| **`hard`** | `HardAgent` — Relational GNN (`GraphModel`) guiding PVS Minimax (`valueMix: 0.32`, `policyMix: 0.42`, `policyDepth: 3`, `width: 6`, `pvs: true`, `reductions: true`, `rescueLoss: true`) | `HardAgent` — Relational GNN (`GraphModel`) guiding PUCT MCTS (`rolloutPlies: 0`, `verifyDefense: true`, `contestedReply: 'ring'`, `recontestPair: true`) + `ResponseGuide` for eligible 4P openings |

> **Note on `LearnedAgent` (PPO MLP):** `ai-learned.ts` implements a sub-millisecond pure-TypeScript 2-player PPO policy (`431 -> 256 -> 256 -> 448`, trained in `tools/rl/python`). Although its file comment refers to an earlier `"Hard"` slot, it is **not** currently exported from `src/index.ts` or wired into the browser UI—the live **Hard AI** uses the relational GNN in `ai-hard.ts`.

## Core AI Components

### 1. Relational Graph Neural Network (`src/graph/`)

Exported from PyTorch (`tools/training-runner/python`) into `src/graph/checkpoint.json` as row-major `Float32Array` weights:

- **`features.ts`:** Encodes any board state into a shared 13-station graph with **7 edge relations** (`adjacent`, `open slot`, `first-color arrow out/in`, `other-color arrow out/in`, `locked pair`), **24 node features** per seat/station, **40 global context features** per seat, and **32 action features** per candidate move. Shared verbatim between TypeScript inference and training data export.
- **`model.ts` (`GraphModel`):** Dependency-free forward pass:
  - Node input projection (`24 -> hidden`, ReLU)
  - Up to 6 relational message-passing layers (`(7 + 1) * hidden -> hidden`, residual + ReLU)
  - Seat embedding (`40 + 4 * hidden -> seats`, ReLU)
  - **Value head** (`seats -> 1` linear) predicting per-seat win-share logits
  - **Policy head** (`seats + 2 * hidden + 32 -> policy -> 1`) scoring legal candidate moves
- **`guide.ts` (`GraphGuide`):** Bridges `GraphModel` into search by blending GNN log-odds with handcrafted evaluation (`valueMix`), mixing GNN move priors into move ordering (`policyMix` up to `policyDepth`), caching identical observations per turn, and supporting `rescueLoss` (revisiting policy if minimax finds a forced loss).
- **`response.ts` & `bridge.ts` (`ResponseGuide` + `opening.json`):** Specialized 4-player opening and recovery advisor for seats 1 and 3 on alternating-color patterns (`pathPattern[0] !== pathPattern[1]`) before first place is decided. Offers root priority boosts (e.g., *Return bridge*, *Rebuild at home*, *Opening advice*) without forcing moves.

### 2. Search Engines (`ai-minimax.ts`, `ai-mcts.ts`, `src/search/`)

- **`MinimaxAgent` (`ai-minimax.ts`):** Two-player iterative-deepening minimax with alpha-beta pruning, optional Principal Variation Search (`pvs`), late-move reductions (`reductions`), verified tactical mates (`MATE = 10_000`), and selective root/interior beam widths.
- **`MCTSAgent` (`ai-mcts.ts`):** Three- and four-player multi-seat MCTS maintaining one utility vector per seat (each node maximizes the utility of the active seat), using PUCT selection weighted by move priors and Boltzmann-sampled rollouts (or direct GNN leaf evaluation when `rolloutPlies === 0`).
- **`src/search/`:** Shared tactical and evaluation subsystem:
  - `evaluate.ts`: Handcrafted static evaluation across four weight groups (`plan`, `progress`, `safety`, `control`), tracking supported walks, cut vulnerability (`worstCut`, dependent rings), and one-move wins.
  - `policy.ts`: Static move ordering (`order`) and immediate-win detection (`canFinish`).
  - `proof.ts`: Forced-finish verification (`checkForcedFinish`).
  - `routes.ts`, `setups.ts`, `intervene.ts`, `position.ts`, `utility.ts`, `common.ts`: Route-distance utilities, base-post setup scoring, defensive intervention checks, and shared search telemetry types.
- **`src/competitive/`:** Parallel experimental search/evaluation modules (`minimax.ts`, `mcts.ts`, `evaluate.ts`, `proof.ts`, etc.) used for benchmarking competitive variants.

### 3. Position Inspector (`inspect.ts`)

`inspectPosition(state, compare = false, timeMs = DEFAULT_SEARCH_MS)` runs a read-only analysis designed for the client's Web Worker:

1. Computes **pre-search GNN seat win-share estimates** (softmax over seat value logits) alongside each seat's ring count, safe rings, and base station.
2. Ranks all legal moves using the raw GNN policy head.
3. When `compare === true`, runs both **Medium** (heuristic search) and **Hard** (GNN-guided search) under the same `timeMs` budget and seed, returning each agent's chosen move, its pre-search GNN rank, search metrics (plies/nodes/cutoffs or simulations/visits), tactical flags (`proofReplies`, `avoidedReplies`, `rescue`), rule advice, and an alternative candidate shortlist.

### 4. Other Agents

- **`LocalHumanAgent` (`human-local.ts`):** Resolves `move()` when the UI submits a human click/drag action.
- **`RandomAgent` & `WeightedRandomAgent` (`ai-random.ts`):** Seeded uniform and category-weighted random baselines.
- **`ScriptedAgent` (`scripted-agent.ts`):** Deterministic replay agent for tests and scripted scenarios.
- **`src/sandbox/templates/`:** Reserved scaffold for future user-authored custom AI templates.

## Testing

```bash
npm run test:agents
npm run typecheck --workspace=packages/agents
```

Tests in `packages/agents/tests/` verify Minimax, MCTS, `HardAgent`, `ResponseGuide`, `LearnedAgent`/policy numerical fixtures, `RandomAgent`, `LocalHumanAgent`, and `ScriptedAgent`.
