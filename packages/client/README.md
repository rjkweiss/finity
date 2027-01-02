# `@finity/client` — Finity AI Playground Web Application

`@finity/client` is the interactive browser interface for Finity, built with **React 18**, **TypeScript**, **Vite**, **Zustand**, and **p5.js** (`react-p5`). It provides three integrated views—**Play**, **Agents**, and **Replay**—while executing all AI search and GNN inference off the main thread in **Web Workers** so the board stays responsive.

Live deployment: [https://finity-orcin.vercel.app/](https://finity-orcin.vercel.app/)

## Architecture Overview

```text
App.tsx (owns GameOrchestrator, seat selections, active tab, history ViewIndex)
  ├── Header.tsx             Tab switcher + Play/Pause/Step/Reset/History controls
  ├── PlayView.tsx           Interactive p5.js board (FinityCanvas) + PlayerPanel + MoveLog
  ├── AgentsView.tsx         Position inspector & Medium vs. Hard side-by-side comparison
  └── ReplayView.tsx         Engine-faithful replay of finished, live, or imported .json records
        │
        ▼
orchestrator.ts (React-free turn loop) ──► @finity/engine + @finity/recorder
        │
        ▼
WorkerSearchAgent ──(postMessage)──► workers/search.worker.ts ──► @finity/agents
```

### Key Architectural Decisions

1. **Headless `GameOrchestrator` (`src/orchestrator.ts`):** Owns the authoritative turn loop, legality checks, move timers, repetition tracking, and `GameRecorder` hooks—completely decoupled from React and p5.js so it can be unit-tested headlessly and reused by `tools/selfplay`.
2. **Non-blocking Web Workers (`src/agents/workerSearchAgent.ts`, `src/workers/`):** Built-in Easy, Medium, and Hard agents run inside `search.worker.ts` using the plain-JSON `searchProtocol.ts` contract (`init`, `move`, `inspect`). Because synchronous search inside a single-threaded worker cannot check an `AbortSignal` mid-loop, cancellation immediately terminates and respawns the worker.
3. **Non-destructive History Navigation (`src/historyNav.ts`):** Stepping backward/forward in the Play tab reconstructs earlier positions by replaying moves from `initialState` without mutating or undoing the live game.

## Views & Components (`src/components/`)

| Component | Purpose |
| :--- | :--- |
| `App.tsx` | Root component. Owns `GameOrchestrator`, maps seat dropdowns (`ai-easy`, `ai-medium`, `ai-hard`, `ai-random`, `human-loc`) to agents, and disposes old orchestrators/workers cleanly on reset or seat change. |
| `PlayView.tsx` | Live gameplay view combining the interactive board canvas, per-seat controls, and move log. |
| `AgentsView.tsx` | **AI Decision Inspector.** Runs `inspectPosition()` in a dedicated search worker on either the live board or any historical move. Displays: (1) pre-search GNN seat win-share bars, ring/safe-ring counts, and base positions; (2) top legal moves ranked by raw GNN priors; (3) side-by-side **Medium (heuristic)** vs. **Hard (GNN-guided)** search under an identical time budget (`DEFAULT_SEARCH_MS`), with chosen move, pre-search GNN rank, plies/nodes/cutoffs or MCTS simulations, tactical notes, rule advice, and an expandable candidate shortlist table. |
| `ReplayView.tsx` | Engine-faithful replay viewer. Loads the latest finished game, the in-progress live game, or any imported `.json` `GameRecord`, with step-by-step scrubbing, `600 ms` autoplay, and JSON export. |
| `FinityCanvas.tsx` | p5.js board renderer wired to the `src/rendering/` modules. |
| `PlayerPanel.tsx` | Seat configuration panel (`Local Human`, `Random Moves AI`, `Easy AI`, `Medium AI`, `Hard AI`; `Remote Human` and `Custom AI` are present as disabled placeholders for future server integration). |
| `MoveLog.tsx` & `Header.tsx` | Chronological move history list and top-level navigation/transport bar. |

## Rendering Pipeline (`src/rendering/`)

| File | Responsibility |
| :--- | :--- |
| `layout.ts` | Responsive geometric layout converting board topology into canvas coordinates for 2-, 3-, and 4-player boards. |
| `displayHandler.ts` | Draws hexagonal stations, directional black/white bridges, stacked rings, blockers, base posts, and the 8-cone path pattern. |
| `boardHitTest.ts` | Maps pointer coordinates to stations, bridge slots, and interactive piece targets. |
| `moveInputHandler.ts` | Translates multi-step user clicks/interactions into validated `MoveAction` objects. |
| `moveMarks.ts` | Visual highlights for legal destinations, last-move indicators, and candidate move overlays. |

## Scripts & Portable Single-File Build

Run from the repository root (or with `--workspace=packages/client`):

```bash
npm run dev                  # Start Vite dev server
npm run build                # Type-check and build production bundle to packages/client/dist
npm run test:client          # Run client unit tests (orchestrator, historyNav, layout, input, recorder)
```

### Offline Portable Bundle (`build-portable.mjs`)

For conference booths or offline demos without a server, you can package the entire client, CSS, images, and an inline IIFE Blob search worker into a single standalone `.html` file:

```bash
node packages/client/build-portable.mjs [output.html]
```

By default, this writes `packages/client/dist/Finity.html` without affecting the standard Vercel/Vite deployment.
