# `tools/selfplay/` — Headless Benchmarking, Strict Replay & Weight Tuning

`tools/selfplay/` provides headless Node.js scripts for evaluating Finity agents at scale, verifying BGA log replays strictly against `@finity/engine`, and systematically tuning handcrafted heuristic weights.

## Files

| File | Purpose |
| :--- | :--- |
| `selfplay.ts` | **Headless Self-Play Runner.** Runs seeded paired-seat matches between two agent configurations through the real `GameOrchestrator` (enforcing exact browser rules: legality, no-undo, threefold repetition void, 10-round forced draw, and move cap). |
| `strict-replay.ts` | **Strict Replay Verifier.** Replays parsed BGA games move-by-move, asserting turn order, slot occupancy, and membership in `legalMoves(state, color)`. Uses depth-first search to disambiguate which of a player's two blockers moved (since BGA logs record only the destination). Used by `tools/parsers/build-records.ts`. |
| `tune.ts` | **Overnight Weight Tuner.** Coordinates one-at-a-time sweeps over tunable heuristic weights (by default testing half-strength and double-strength factors), re-validates promising changes on fresh patterns, and generates Markdown/CSV/JSON reports plus replayable `GameRecord` folders. |

## Key Design Choices in `selfplay.ts`

- **Paired seats:** Every pair of games shares the same 8-cone path pattern with agents swapping seats, canceling out pattern luck and first-mover advantage.
- **Graded non-wins:** Because many Finity games end in draws or hit the move cap, non-wins are also graded by which side finished closer to completing a path, with a **sign test** assessing statistical significance.
- **Resumable & sharded:** Results stream one game at a time to JSONL. Use `--shard i/n` to parallelize across multiple processes and `--summarize` to merge shard outputs.
- **Reproducibility note:** Passing `--seed` fixes patterns and RNG streams, but time-budgeted search varies with CPU load; for bit-exact reproducibility, fix search depth and lift the time limit (`timeMs=inf`).

## Usage Examples

Run from the repository root:

```bash
# Preview the weight-tuning plan and time estimate without playing games
npx tsx tools/selfplay/tune.ts --dry-run

# Run overnight weight tuning (macOS: prevent sleep with caffeinate)
caffeinate -i npx tsx tools/selfplay/tune.ts
```

Re-running `tune.ts` resumes automatically, skipping completed comparisons. Outputs are written to `runs/tune/<name>/`, including:
- `results.md`, `results.csv`, `results.json`
- `comparisons/<nn>-<weight>-x<factor>/` (per-game `shard-*.jsonl`, logs, and `records/` viewable in the browser Replay tab)
- `share-with-tony/` (curated record folders of the best comparisons per metric)
