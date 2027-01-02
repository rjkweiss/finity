# `data/` — Human Game Corpus (Board Game Arena)

`data/` stores the repository's real-world human Finity game corpus scraped from Board Game Arena (BGA), along with the engine-validated `GameRecord` JSON files derived from it.

## Directory Contents

| Path | Count / Type | Description |
| :--- | :--- | :--- |
| `data/logs/*.txt` | 532 text files | Raw BGA move logs named `<gameId>.txt`, containing turn-by-turn actions, orphan-removal annotations, and game winners. |
| `data/path_patterns.txt` | 1 text/HTML dump | Scraped BGA HTML blocks mapping `<gameId>` lines to each game's 8-cone black/white target path pattern (`pathWhiteSide` / `pathBlackSide`). |
| `data/records/*.json` | 74 JSON files | Engine-validated `GameRecord` v1 files built by joining `data/logs/` and `data/path_patterns.txt` through `tools/parsers/build-records.ts` and `tools/selfplay/strict-replay.ts`. |

## How Records Are Generated

Not every raw log in `data/logs/` has a matching entry in `data/path_patterns.txt`, and only matched games that pass strict move-by-move engine replay (confirming legality, orphan counts, and final winner) are emitted to `data/records/`.

To rebuild or validate the corpus from the repository root:

```bash
npx tsx tools/parsers/build-records.ts data/logs data/path_patterns.txt data/records
```

## Downstream Consumers

- **Replay tab (`packages/client`):** Any file in `data/records/*.json` can be imported directly into `ReplayView` to step through real human games or analyze them in `AgentsView`.
- **Engine verification (`tools/parsers/replay-validator.ts`):** Uses the real human corpus to verify `@finity/engine` rule fidelity (especially `clearOrphans`, `checkVictory`, and `raceDistance`).
- **Imitation learning & GNN training:** Consumed by `tools/rl/export-imitation.ts` and `tools/training-runner/src/import.ts`.
