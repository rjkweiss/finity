# `@finity/training-runner` — Relational GNN & 4-Player Response Training Pipeline

`@finity/training-runner` is the offline self-play, feature-export, PyTorch training, parity-verification, and auditing pipeline that produces the **relational Graph Neural Network (`packages/agents/src/graph/checkpoint.json`)** and **4-player opening/recovery model (`opening.json`)** deployed in the browser playground's **Hard AI**.

Every training iteration runs strictly offline (`cycle.py` never overwrites the deployed `checkpoint.json` automatically), and pattern families are split via `split.json` so held-out test families are reserved exclusively for match evaluation.

## Pipeline Overview

```text
1. Match Generation (matches.py ──► src/runner.ts)
     Plays seeded 2P/3P/4P self-play & benchmark games via @finity/agents
        │
2. Feature Export (src/export.ts / src/export-responses.ts)
     Replays compact trajectories using shared packages/agents/src/graph/features.ts
        │
3. PyTorch Training (python/train.py, fit_policy.py, fit_responses.py)
     Trains StationNet (relational message-passing GNN) on terminal returns & search policies
        │
4. Numerical Parity & Audits (src/probe.ts + python/parity.py + audits/*.ts)
     Verifies PyTorch and pure-TypeScript GraphModel agree numerically before deployment
```

## TypeScript Modules (`src/` & `audits/`)

| File | Responsibility |
| :--- | :--- |
| `src/runner.ts` | Executes one seeded game per stdin JSONL line across `medium`, `hard`, or `variant` profiles (configured via `HARD_MODEL`/`HARD_CONFIG` and `VARIANT_MODEL`/`VARIANT_CONFIG`). Scheduled in parallel by `python/matches.py`. |
| `src/records.ts` | Compact `Episode` trajectory representation, canonical starting states, terminal outcome extraction, and path-pattern family grouping. |
| `src/export.ts` | Replays compact trajectories without search calls and emits packed feature arrays (`META=12`, `K=32` candidates, `KEEP=20`) for `train` or `dev` splits defined in `split.json`. |
| `src/export-responses.ts` | Exports specialized 4-player opening/recovery training examples for `ResponseGuide`. |
| `src/convert.ts` & `src/import.ts` | Strictly verifies standard browser `GameRecord` JSON files (checking initial state, Zobrist hash, move legality, and engine finish/draw) and imports deduplicated trajectories into `train` or `dev` JSONL splits. |
| `src/probe.ts` | Runs a JSON checkpoint through the TypeScript `GraphModel` on `probes.json` positions and dumps inputs, value outputs, and policy logits for PyTorch-vs-TS numerical parity checks. |
| `audits/history.ts`, `audits/play.ts`, `audits/tactics.ts` | Diagnostic audit scripts for evaluating historical checkpoints, live play behavior, and tactical benchmarks. |

## Python Modules (`python/`)

Install pinned dependencies (`numpy==2.3.5`, `torch==2.9.1`):

```bash
pip install -r tools/training-runner/python/requirements.txt
```

| File | Responsibility |
| :--- | :--- |
| `network.py` | PyTorch `StationNet` architecture matching `packages/agents/src/graph/features.ts` (`N=13` stations, `S=4` seats, `F=24` node features, `C=40` global features, `R=7` edge relations, `A=32` action features) and binary dataset loader. |
| `train.py` | Fits `StationNet` value and policy heads to Monte Carlo terminal returns and search recommendations. |
| `cycle.py` | Runs one bounded offline self-play + export + training + evaluation iteration and logs results via `journal.py` without touching the deployed checkpoint. |
| `matches.py` | Multi-worker match scheduler driving `src/runner.ts` across pattern splits. |
| `fit_policy.py`, `collect_responses.py`, `fit_responses.py` | Policy-head fitting and 4-player response-model collection/training (`response-probe.json`). |
| `parity.py` | Compares PyTorch `StationNet` outputs against `src/probe.ts` TypeScript `GraphModel` outputs to guarantee bit-level/float32 export fidelity. |
| `journal.py` & `report.py` | Experiment journaling and round-by-round summary reporting. |
| `test_learning.py` & `test_responses.py` | Automated Python tests for the GNN training and 4-player response pipelines. |

## Key Data & Config Files

- **`split.json`:** Defines disjoint `train`, `dev`, and held-out test pattern families to prevent leakage.
- **`probes.json` & `response-probe.json`:** Fixed real-game probe positions used for numerical parity checks across PyTorch and TypeScript.

## Common Commands

```bash
# Typecheck TypeScript runner and exporters
npm run typecheck --workspace=tools/training-runner

# Import validated GameRecord files into a training split
npx tsx tools/training-runner/src/import.ts --out <out.jsonl> --split train data/records/*.json

# Export features for PyTorch training
npx tsx tools/training-runner/src/export.ts --split train --out <prefix> <episodes.jsonl>

# Run numerical parity probes against a checkpoint
npx tsx tools/training-runner/src/probe.ts packages/agents/src/graph/checkpoint.json
```
