# `tools/` — Offline Data, Self-Play & Machine Learning Pipelines

`tools/` contains four independent research and engineering suites that run outside the browser. Every tool imports `@finity/engine` (and `@finity/agents` / `@finity/recorder` where needed) directly so offline experiments, data validation, and model training stay 100% consistent with the live browser playground.

## Which Tool Should I Use?

| Subdirectory | Package | What It Does | When to Use It |
| :--- | :--- | :--- | :--- |
| `tools/parsers/` | `@finity/parsers` | Parses raw BGA logs (`data/logs/`) and HTML path patterns (`data/path_patterns.txt`) into engine-validated `GameRecord` JSONs (`data/records/`). | Building/validating the human game dataset or regression-testing engine rules against real games. |
| `tools/selfplay/` | *(workspace scripts)* | Paired-seat head-to-head agent benchmarking, strict replay verification, and overnight heuristic weight tuning. | Measuring whether a search/heuristic change actually improves play, or tuning handcrafted evaluation weights. |
| `tools/training-runner/` | `@finity/training-runner` | Offline PyTorch training, self-play data generation, parity testing, and auditing for the **relational GNN (`HardAgent`)** and **4-player `ResponseGuide`**. | Training, evaluating, or auditing the GNN model deployed in the live browser's **Hard AI**. |
| `tools/rl/` | *(TS + Python suite)* | 2-player headless RL environment, stdio bridge to PyTorch, potential-based heuristic reward shaping (`H1`), behavioral cloning (`train_bc.py`), and masked PPO (`train_ppo.py`). | Running RL / imitation-learning research experiments on how heuristics affect RL training (`LearnedAgent` MLP policy). |

## Running Tool Tests

TypeScript tests across `tools/` are wired into the root Vitest workspace under the `parsers` project:

```bash
npm run test:parsers
```

Python unit tests live inside `tools/rl/python/` (`pytest`) and `tools/training-runner/python/` (`test_learning.py`, `test_responses.py`). See each subdirectory's README for exact setup and commands.
