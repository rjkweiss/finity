#!/usr/bin/env bash
# Expand the Round 3 teacher dataset and fine-tune the chosen clone against a mixed opponent pool.
# Partial matches are replaced.
# Run from the repository root. Check tools/rl/README.md and the output paths before starting.

set -u -o pipefail
ROOT=data/imitation
SHARDS="${SHARDS:-4}"
mkdir -p "$ROOT/records" runs

# Print a timestamped progress heading.
# Arguments: $1 identifies the current stage.
# Returns: Exit status of the final echo.
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }

# Count JSON record filenames directly in one directory.
# Arguments: $1 is the record directory.
# Returns: Prints the count and tolerates an empty or missing directory.
count() { ls "$1" 2>/dev/null | grep -c '\.json$' || true; }

# Check for the named run's final checkpoint.
# Arguments: $1 is the run name.
# Returns: Zero if runs/$1/final.pt exists as a file, nonzero otherwise.
done_run() { [ -f "runs/$1/final.pt" ]; }

# Skip a complete dataset or replace its partial records and launch sharded matches.
# Arguments: $1 names the dataset, $2 and $3 are agent specs, $4 is the game count and $5 is the
#   seed.
# Returns: Zero on normal completion even when fewer records than requested were written. Inspect
#   the shard logs.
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
