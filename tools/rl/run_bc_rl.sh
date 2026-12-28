#!/usr/bin/env bash
# Finity RL: step 2 of the route to a competitive learned agent.
#
#   A. two bigger copies of Medium (hidden 512 and 1024, 20 epochs) next to the existing one (256, 10 epochs)
#   B. pick the copy that scores best against Easy (validation accuracy breaks a tie)
#   C. RL on top of that copy against Easy, two arms that differ only in shaping (own, none), 500,000 steps each
#   D. zip the results
#
# Run from the repo root with the .venv active and the Mac plugged in:
#     caffeinate -i bash tools/rl/run_bc_rl.sh
# About 100 minutes (estimate: about 10 for A, about 45 per RL arm). Safe to stop and start again: finished runs
# are skipped (a run counts as finished when it has final.pt).

set -u -o pipefail
DATA=data/imitation/medium-v1
mkdir -p runs
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }
done_run() { [ -f "runs/$1/final.pt" ]; }

step "A. bigger copies of Medium (about 10 min)"
for spec in "bc-h512-e20 512" "bc-h1024-e20 1024"; do
    set -- $spec
    if done_run "$1"; then echo "skip $1 (finished)"; continue; fi
    python tools/rl/python/train_bc.py --name "$1" --data "$DATA" --hidden "$2" --epochs 20 --eval-every 0 || echo "FAILED: $1"
done

step "B. pick the copy that plays best against Easy"
python - <<'PY' | tee runs/bc-choice.txt
import csv, json
from pathlib import Path
rows = []
for name in ("bc-medium-v1", "bc-h512-e20", "bc-h1024-e20"):
    run = Path("runs") / name
    if not (run / "final.pt").exists():
        print(f"{name}: not available")
        continue
    evals = list(csv.DictReader(open(run / "eval.csv")))
    last = max(int(r["iteration"]) for r in evals) if evals else None
    score = {r["opponent"]: float(r["score"]) for r in evals if int(r["iteration"]) == last}
    val_acc = float(list(csv.DictReader(open(run / "metrics.csv")))[-1]["val_acc"])
    hidden = json.loads((run / "config.json").read_text())["hidden"]
    rows.append((score.get("easy", -1.0), val_acc, name, hidden, score))
    print(f"{name}: hidden {hidden}, validation accuracy {val_acc:.3f}, final scores {score}")
best = max(rows)
print(f"CHOICE {best[2]} {best[3]}")
PY
read -r BEST HIDDEN < <(grep '^CHOICE' runs/bc-choice.txt | awk '{print $2, $3}')
echo "RL starts from $BEST (hidden $HIDDEN)"

step "C. RL on top of $BEST against Easy, shaping own then none (about 45 min each)"
for shaping in own none; do
    name="rl-from-bc-$shaping-s1"
    if done_run "$name"; then echo "skip $name (finished)"; continue; fi
    python tools/rl/python/train_ppo.py --name "$name" --init-from "runs/$BEST/final.pt" --hidden "$HIDDEN" \
        --opponents easy --shaping "$shaping" --lr 0.0001 --ent-coef 0.001 --total-steps 500000 \
        --eval-every 50 --eval-opponents random easy medium || echo "FAILED: $name"
done

step "D. collecting results into runs/bc-rl-results.zip"
rm -f runs/bc-rl-results.zip
for d in runs/bc-medium-v1 runs/bc-h512-e20 runs/bc-h1024-e20 runs/rl-from-bc-own-s1 runs/rl-from-bc-none-s1; do
    [ -f "$d/eval.csv" ] && zip -q runs/bc-rl-results.zip "$d/config.json" "$d/eval.csv" "$d/metrics.csv"
done
zip -q runs/bc-rl-results.zip runs/bc-choice.txt
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/bc-rl-results.zip."
