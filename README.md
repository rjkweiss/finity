# Finity AI Playground

**Finity AI Playground** is an interactive, browser-based research platform for playing, replaying, and inspecting human and AI decision-making in **Finity**, a 2-to-4-player abstract strategy board game inspired by finite state machines. Developed in collaboration with Professor Tony Mullen, the repository combines a zero-dependency pure game engine, client-side search and Graph Neural Network (GNN) agents, a React/p5.js playground, a Board Game Arena (BGA) log ingestion pipeline, and offline reinforcement learning and GNN training pipelines.

Live prototype: [https://finity-orcin.vercel.app/](https://finity-orcin.vercel.app/)

## About the Game: Finity

Finity is played on a board of interlocking hexagonal stations connected by directional arrow slots. At the start of each game, 8 black-and-white path indicators are stacked in the center to define a randomized **8-symbol binary target pattern**.

- **Objective:** Build a legal 8-step path of shared black-and-white directional bridges from your **base post** to the **center station (`C`)** whose color sequence exactly matches the target pattern.
- **Shared Bridges & Rings:** Bridges are shared resources that any player can traverse, reverse, or (with control of the destination station) remove. Players place rings on stations reachable by a legal partial path; passing through an intermediate station $k$ times requires at least $k$ of your rings there.
- **Orphaning:** If an opponent cuts or reverses a bridge so that a ring no longer has a legal partial path from its owner's base post, that ring is immediately **orphaned** and removed from the board.
- **Additional Rules:** Players can place/remove blockers, relocate their base post (if at least one legal ring remains), and are bound by a **no-undo rule**, **threefold repetition void**, **forced draw** on inactivity, and **anti-kingmaker restrictions** in 3- and 4-player games.

## Architecture at a Glance

The codebase is an npm workspace monorepo designed around one strict principle: **the game rules live in a single pure TypeScript engine (`@finity/engine`) with zero browser or DOM dependencies**. Every other layer—browser play, Web Workers, game replay, BGA log validation, self-play tournaments, and Python ML training—reuses that exact engine so rules never drift.

```text
Browser (packages/client)
  ├── PlayView / ReplayView / AgentsView (React + p5.js)
  ├── GameOrchestrator (headless turn loop) ──► @finity/recorder (GameRecord JSON)
  └── Web Worker (search.worker.ts) ──────────► @finity/agents
                                                  ├── Easy / Medium: Heuristic Minimax (2P) & MCTS (3–4P)
                                                  └── Hard: Relational GNN + Guided Minimax / MCTS
                                                        ▲
                                                        │ exported JSON weights (pure TS, no ONNX/WASM)
Offline Research & Training (tools/)                    │
  ├── tools/parsers          BGA raw logs (data/logs) ──► validated GameRecords (data/records)
  ├── tools/selfplay         Paired-seat tournaments, strict replay, heuristic weight tuning
  ├── tools/training-runner  Relational GNN + 4P ResponseGuide training (PyTorch ──► checkpoint.json)
  └── tools/rl               PPO reinforcement learning & behavioral cloning (Node stdio ◄─► PyTorch)
```

## Workspace & Directory Map

| Path | Package / Role | Purpose | Documentation |
| :--- | :--- | :--- | :--- |
| `packages/engine` | `@finity/engine` | Pure, immutable Finity rules, topology, FSM path analysis, race distance, Zobrist hashing | `packages/engine/README.md` |
| `packages/agents` | `@finity/agents` | Unified `PlayerAgent` contract, Minimax, MCTS, relational GNN (`HardAgent`), PPO MLP (`LearnedAgent`), position inspector | `packages/agents/README.md` |
| `packages/recorder` | `@finity/recorder` | Engine-faithful `GameRecord` v1 recorder and JSON serialization/validation | `packages/recorder/README.md` |
| `packages/client` | `@finity/client` | React + Vite + p5.js web app (Play, Agents Inspector, Replay) and portable single-file HTML builder | `packages/client/README.md` |
| `server` | `@finity/server` | Planned Fastify/WebSocket/PostgreSQL/S3 backend scaffold for remote play and custom agent hosting | `server/README.md` |
| `data` | Corpus | 532 raw BGA game logs, scraped path patterns, and 74 engine-validated JSON game records | `data/README.md` |
| `tools/parsers` | `@finity/parsers` | Converts BGA text logs + HTML path patterns into validated `GameRecord` JSON files | `tools/parsers/README.md` |
| `tools/selfplay` | Self-play suite | Paired-seat head-to-head benchmarking, strict replay validation, overnight heuristic weight tuning | `tools/selfplay/README.md` |
| `tools/training-runner` | `@finity/training-runner` | Offline PyTorch training, parity checking, and self-play evaluation for the deployed relational GNN | `tools/training-runner/README.md` |
| `tools/rl` | RL / BC suite | 2-player headless RL environment, stdio bridge, reward shaping, behavioral cloning, and masked PPO | `tools/rl/README.md` |

## Guided Reading Path (For Advisors & Collaborators)

If you want to understand the project without reading every source file:

1. **Try the live system first:** Open [https://finity-orcin.vercel.app/](https://finity-orcin.vercel.app/), play a few turns in **Play**, then open the **Agents** tab to inspect pre-search GNN estimates and run Medium (heuristic) vs. Hard (GNN-guided) side-by-side on the same position.
2. **Understand the rules & mathematical core:** Read `packages/engine/README.md`, focusing on `path-analyzer.ts`, `layered.ts`, and `race.ts` (how the engine computes exact route distance to victory).
3. **Understand the AI architecture:** Read `packages/agents/README.md` to see how `HardAgent` pairs a client-side relational GNN with 2-player PVS Minimax and 3–4-player PUCT MCTS, and how `inspectPosition()` powers the live comparison UI.
4. **Understand the ML training workflows:**
   - For the **deployed GNN (`Hard AI`)**, read `tools/training-runner/README.md`.
   - For the **PPO / Behavioral Cloning & heuristic reward-shaping experiments**, read `tools/rl/README.md`.
   - For **empirical evaluation and weight tuning**, read `tools/selfplay/README.md`.

## Quick Start

### Prerequisites

- **Node.js** (v18+ recommended) and **npm**
- **Python 3.10+** with PyTorch and NumPy (only needed for offline ML training in `tools/training-runner/python` or `tools/rl/python`)

### Install & Run Locally

```bash
npm install
npm run dev
```

This launches the Vite dev server for `packages/client`.

### Common Commands

| Command | Description |
| :--- | :--- |
| `npm run dev` | Start the browser playground (`packages/client`) in development mode |
| `npm run build` | Type-check and build the production client bundle (`packages/client/dist`) |
| `npm test` | Run the full Vitest workspace test suite (`engine`, `agents`, `recorder`, `parsers`, `client`) |
| `npm run test:engine` | Run `@finity/engine` tests only |
| `npm run test:agents` | Run `@finity/agents` tests only |
| `npm run test:recorder` | Run `@finity/recorder` tests only |
| `npm run test:parsers` | Run `tools/` tests (`parsers`, `rl`, `training-runner`) |
| `npm run test:client` | Run `@finity/client` tests only |
| `npm run typecheck` | Run `tsc --noEmit` across all workspaces |
| `npm run lint` | Run ESLint across all `.ts` and `.tsx` files |
| `npm run server:dev` | Start the backend scaffold in watch mode (`server/`) |

## Deployment

The browser application deploys directly to **Vercel** via `vercel.json`:

- **Build command:** `npm run build`
- **Output directory:** `packages/client/dist`
- **SPA routing:** All non-asset routes rewrite to `/index.html`, while `/assets/*` are served with immutable long-term cache headers.

For offline or booth demos without internet access, `packages/client/build-portable.mjs` can also bundle the entire client, assets, and search Web Worker into a single self-contained HTML file.
