# `tools/rl/` — Reinforcement Learning & Behavioral Cloning Pipeline

`tools/rl/` is the 2-player reinforcement learning (RL) and imitation-learning (behavioral cloning) research pipeline. It is specifically designed to study **how heuristics (such as potential-based reward shaping and teacher imitation) affect RL training in Finity**, training a compact masked MLP policy (`431 -> 256 -> 256 -> 448`, ~291K parameters) that can be exported to pure TypeScript (`packages/agents/src/learned-policy.ts`).

> **Relationship to `Hard AI`:** This pipeline trains `LearnedAgent` (the 2-player PPO/BC MLP policy). The live browser's **Hard AI** currently uses the relational GNN trained in `tools/training-runner/`.

## Cross-Language Architecture

To guarantee zero rules drift between TypeScript and Python, the game engine stays in Node.js while PyTorch runs tensor updates (using Apple MPS when available, falling back to CPU):

```text
Python Learner (train_ppo.py / vec_env.py)
        ▲
        │ newline-delimited JSON over stdin/stdout (protocol v1, ~1 KB/step)
        ▼
Node Bridge (env-server.ts) ──► FinityEnv (finity-env.ts) ──► @finity/engine
                                   ├── rl-encoding.ts (431-dim obs, 448 action space)
                                   ├── race-shaping.ts (H1 potential-based shaping)
                                   └── built-in opponent (random / easy / medium)
```

## TypeScript Components (`tools/rl/*.ts`)

| File | Responsibility |
| :--- | :--- |
| `finity-env.ts` | Headless single-agent RL environment (`reset`, `step`, observation, legal-action mask, terminal `+1 / 0 / -1` reward). Embeds the opponent inside `step()`, throws on illegal actions (to catch masking bugs immediately), and distinguishes engine termination (`terminated`) from move-cap cutoffs (`truncated`). |
| `env-server.ts` | Line-delimited JSON stdio bridge exposing `FinityEnv` (`spec`, `init`, `reset`, `step`, `close`) to Python workers (`npx tsx tools/rl/env-server.ts`). |
| `rl-encoding.ts` | Shared 2-player state/action encoder (`408` binary station/slot features + `23` global features = `431` inputs; `448` discrete action indices). Mirrored by `packages/agents/src/rl-encoding.ts`. |
| `race-shaping.ts` | **Heuristic Switch H1:** Potential-based reward shaping ($\text{bonus} = \gamma \Phi(s') - \Phi(s)$, Ng, Harada & Russell 1999) derived from `raceDistance` and objective distance, with three experimental arms: `full`, `race-urgency`, and `own`. |
| `export-imitation.ts` | Replays `GameRecord` JSON files (from `selfplay.ts` or `data/records/`) into compact binary datasets (`binary.u8`, `globals.f32`, `mask.bits`, `action.u16`, `outcome.i8`, `value_weight.u8`, `meta.json`) for behavioral cloning. |
| `run_*.sh` | Batch experiment runner scripts (`run_imitation.sh`, `run_bc_rl.sh`, `run_seeds.sh`, `run_queue.sh`, `run_round3.sh`, `run_round4.sh`). |

## Python Components (`tools/rl/python/`)

Install dependencies (`numpy`, `torch`, `pytest`):

```bash
pip install -r tools/rl/python/requirements.txt
```

| File | Responsibility |
| :--- | :--- |
| `finity_env.py` & `vec_env.py` | Python client and vectorized multi-process wrapper talking to `env-server.ts`. |
| `policy.py` | `MaskedActorCritic` MLP (`431 -> 256 -> 256 -> 448`, `tanh` activations) with legal-action logit masking. |
| `ppo_core.py` & `rollout.py` | Masked PPO update step and vectorized rollout collection. |
| `train_ppo.py` | Main masked PPO training CLI. Keeps the learner identical across heuristic conditions; outputs `config.json`, `metrics.csv`, `eval.csv`, and checkpoints (`ckpt_<n>.pt`, `final.pt`) under `runs/<name>/`. |
| `imitation_data.py` & `train_bc.py` | Behavioral cloning loader and trainer (trains the actor via masked cross-entropy and the critic on real terminal outcomes; output checkpoints plug directly into `train_ppo.py --init-from`). |
| `evaluation.py`, `analyze_policy.py`, `summarize_seeds.py` | Paired-seat evaluation against baselines (`random`, `easy`, `medium`), policy diagnostics, and multi-seed aggregation. |
| `export_policy.py` & `make_learned_fixture.py` | Exports the trained actor to `finity-mlp-v1` base64 `float32` JSON for `packages/agents/src/learned-policy.ts`, self-checking PyTorch vs. NumPy parity and embedding numerical test fixtures. |
| `check_device.py` | Verifies MPS / CPU PyTorch device availability. |

## Common Workflows

Run from the repository root:

```bash
# 1. Export imitation dataset from recorded games
npx tsx tools/rl/export-imitation.ts --out data/imitation/medium-v1 --teacher medium data/records

# 2. Train behavioral cloning (imitation) policy
python3 tools/rl/python/train_bc.py --name bc-medium-v1 --data data/imitation/medium-v1 --epochs 10

# 3. Train masked PPO (from scratch or warm-started from BC)
python3 tools/rl/python/train_ppo.py --name baseline-easy --opponents easy --total-steps 500000

# 4. Export actor weights for pure-TypeScript inference
python3 tools/rl/python/export_policy.py runs/baseline-easy/final.pt packages/client/public/models/hard-v1.json
```

## Testing

```bash
npm run test:parsers                 # TypeScript RL tests (encoding, env, shaping, imitation export)
pytest tools/rl/python               # Python RL unit & smoke tests
```
