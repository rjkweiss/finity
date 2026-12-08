#!/usr/bin/env bash
# Finity RL: step 3 of the route to a competitive learned agent.
#
#   A. more Medium games (3,000 against Medium, 1,500 against Easy, 1,500 against weighted random), new seeds
#   B. export them, and train a new 512 copy on all the data (old and new)
#   C. pick the copy that scores best against Medium (Easy breaks a tie)
#   D. RL on top of it against a pool of Easy and Medium, 1,000,000 steps, no shaping
#   E. zip the results
#
# Run from the repo root with the .venv active and the Mac plugged in (best overnight):
#     caffeinate -i bash tools/rl/run_round3.sh
# About 4 hours (estimate: about 70 minutes of games, 5 of training, 2 to 3 hours of RL). Safe to stop and start
# again: finished steps are skipped.

set -u -o pipefail
ROOT=data/imitation
SHARDS="${SHARDS:-4}"
mkdir -p "$ROOT/records" runs
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }
count() { ls "$1" 2>/dev/null | grep -c '\.json$' || true; }
done_run() { [ -f "runs/$1/final.pt" ]; }

play() {   # play NAME SPEC_A SPEC_B GAMES SEED
    local name=$1 a=$2 b=$3 games=$4 seed=$5 dir="$ROOT/records/$1"
    if [ "$(count "$dir")" -ge "$games" ]; then echo "skip $name: $(count "$dir") games already recorded"; return; fi
    rm -rf "$dir" "$ROOT/$name"-*.jsonl "$ROOT/$name"-*.log
    mkdir -p "$dir"
    for i in $(seq 0 $((SHARDS - 1))); do
        npx tsx tools/selfplay/selfplay.ts --a "$a" --b "$b" --games "$games" --seed "$seed" --records "$dir" \
            --out "$ROOT/$name-$i.jsonl" --shard "$i/$SHARDS" > "$ROOT/$name-$i.log" 2>&1 &
    done
    wait
    echo "$name: $(count "$dir") games recorded"
    [ "$(count "$dir")" -lt "$games" ] && echo "FAILED: $name has $(count "$dir") of $games games; carrying on"
    return 0
}

step "A. more Medium games (about 70 min)"
play mm2 medium medium 3000 21
play me2 medium easy 1500 22
play mw2 medium weighted 1500 23

step "B. export, and a new 512 copy trained on all the data (about 5 min)"
if [ -f "$ROOT/medium-v2/meta.json" ]; then
    echo "skip export: $ROOT/medium-v2 exists"
else
    npx tsx tools/rl/export-imitation.ts --out "$ROOT/medium-v2" --teacher medium "$ROOT/records/mm2" "$ROOT/records/me2" "$ROOT/records/mw2" \
        || echo "FAILED: export"
fi
python tools/rl/python/imitation_data.py --check "$ROOT/medium-v1" "$ROOT/medium-v2" | tee "$ROOT/check-v1v2.txt" || echo "FAILED: check"
if done_run bc-h512-v2; then
    echo "skip bc-h512-v2 (finished)"
else
    python tools/rl/python/train_bc.py --name bc-h512-v2 --data "$ROOT/medium-v1" "$ROOT/medium-v2" --hidden 512 --epochs 20 --eval-every 0 \
        || echo "FAILED: bc-h512-v2"
fi

step "C. pick the copy that scores best against Medium"
python - <<'PY' | tee runs/round3-choice.txt
import csv, json
from pathlib import Path
rows = []
for name in ("bc-h512-e20", "bc-h512-v2"):
    run = Path("runs") / name
    if not (run / "final.pt").exists():
        print(f"{name}: not available")
        continue
    evals = list(csv.DictReader(open(run / "eval.csv")))
    last = max(int(r["iteration"]) for r in evals) if evals else None
    score = {r["opponent"]: float(r["score"]) for r in evals if int(r["iteration"]) == last}
    val_acc = float(list(csv.DictReader(open(run / "metrics.csv")))[-1]["val_acc"])
    hidden = json.loads((run / "config.json").read_text())["hidden"]
    rows.append((score.get("medium", -1.0), score.get("easy", -1.0), val_acc, name, hidden))
    print(f"{name}: hidden {hidden}, validation accuracy {val_acc:.3f}, final scores {score}")
best = max(rows)
print(f"CHOICE {best[3]} {best[4]}")
PY
read -r BEST HIDDEN < <(grep '^CHOICE' runs/round3-choice.txt | awk '{print $2, $3}')
echo "RL starts from $BEST (hidden $HIDDEN)"

step "D. RL on top of $BEST against Easy and Medium, 1,000,000 steps (2 to 3 hours)"
NAME=rl-round3-pool-s1
if done_run "$NAME"; then
    echo "skip $NAME (finished)"
else
    python tools/rl/python/train_ppo.py --name "$NAME" --init-from "runs/$BEST/final.pt" --hidden "$HIDDEN" \
        --opponents easy medium --shaping none --lr 0.0001 --ent-coef 0.001 --total-steps 1000000 \
        --eval-every 50 --eval-opponents random easy medium || echo "FAILED: $NAME"
fi

step "E. collecting results into runs/round3-results.zip"
rm -f runs/round3-results.zip
for d in runs/bc-h512-v2 runs/$NAME; do
    [ -f "$d/eval.csv" ] && zip -q runs/round3-results.zip "$d/config.json" "$d/eval.csv" "$d/metrics.csv"
done
zip -q runs/round3-results.zip runs/round3-choice.txt "$ROOT/check-v1v2.txt" "$ROOT/medium-v2/meta.json" "$ROOT"/mm2-*.jsonl "$ROOT"/me2-*.jsonl "$ROOT"/mw2-*.jsonl 2>/dev/null
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/round3-results.zip."
