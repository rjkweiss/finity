#!/usr/bin/env bash
# Finity RL: step 4 of the route to a competitive learned agent.
#
#   A. 10,000 more Medium games (5,000 against Medium, 2,500 against Easy, 2,500 against weighted random)
#   B. export them, and train copies with hidden 512 and 1024 on all the data (about 830,000 examples)
#   C. pick the copy that WINS most often against Medium (wins against Easy break a tie); draws do not count,
#      because round 3 showed a score can rise through draws while wins fall
#   D. RL on top of it against Easy and Medium with a drawn game scored like a loss (--draw-reward -1), so
#      stalling to a draw no longer pays; 1,000,000 steps by default
#   E. zip the results
#
# Needs the draw-reward edits applied first (see the learner guide). Run from the repo root, .venv active, plugged in:
#     caffeinate -i bash tools/rl/run_round4.sh
# About 6 hours (estimate: 2 hours of games, 25 minutes of copies, about 3.3 hours of RL), so best overnight.
# Shorter RL:  RL_STEPS=500000 bash tools/rl/run_round4.sh   (about 1.7 hours less). Safe to stop and restart.

set -u -o pipefail
ROOT=data/imitation
SHARDS="${SHARDS:-4}"
RL_STEPS="${RL_STEPS:-1000000}"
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

step "A. 10,000 more Medium games (about 2 hours)"
play mm3 medium medium 5000 31
play me3 medium easy 2500 32
play mw3 medium weighted 2500 33

step "B. export, and copies with hidden 512 and 1024 on all the data (about 25 min)"
if [ -f "$ROOT/medium-v3/meta.json" ]; then
    echo "skip export: $ROOT/medium-v3 exists"
else
    npx tsx tools/rl/export-imitation.ts --out "$ROOT/medium-v3" --teacher medium "$ROOT/records/mm3" "$ROOT/records/me3" "$ROOT/records/mw3" \
        || echo "FAILED: export"
fi
python tools/rl/python/imitation_data.py --check "$ROOT/medium-v1" "$ROOT/medium-v2" "$ROOT/medium-v3" | tee "$ROOT/check-v1v2v3.txt" || echo "FAILED: check"
for spec in "bc-h512-v3 512" "bc-h1024-v3 1024"; do
    set -- $spec
    if done_run "$1"; then echo "skip $1 (finished)"; continue; fi
    python tools/rl/python/train_bc.py --name "$1" --data "$ROOT/medium-v1" "$ROOT/medium-v2" "$ROOT/medium-v3" \
        --hidden "$2" --epochs 20 --eval-every 0 || echo "FAILED: $1"
done

step "C. pick the copy that wins most often against Medium"
python - <<'PY' | tee runs/round4-choice.txt
import csv, json
from pathlib import Path
rows = []
for name in ("bc-h512-v2", "bc-h512-v3", "bc-h1024-v3"):
    run = Path("runs") / name
    if not (run / "final.pt").exists():
        print(f"{name}: not available")
        continue
    evals = list(csv.DictReader(open(run / "eval.csv")))
    last = max(int(r["iteration"]) for r in evals) if evals else None
    final = {r["opponent"]: r for r in evals if int(r["iteration"]) == last}
    wins = {o: int(r["wins"]) for o, r in final.items()}
    hidden = json.loads((run / "config.json").read_text())["hidden"]
    val_acc = float(list(csv.DictReader(open(run / "metrics.csv")))[-1]["val_acc"])
    rows.append((wins.get("medium", -1), wins.get("easy", -1), val_acc, name, hidden))
    print(f"{name}: hidden {hidden}, validation accuracy {val_acc:.3f}, wins out of 100: {wins}")
best = max(rows)
print(f"CHOICE {best[3]} {best[4]}")
PY
read -r BEST HIDDEN < <(grep '^CHOICE' runs/round4-choice.txt | awk '{print $2, $3}')
echo "RL starts from $BEST (hidden $HIDDEN)"

step "D. RL on top of $BEST against Easy and Medium, a draw scored like a loss, $RL_STEPS steps"
NAME=rl-round4-pool-draw-s1
if done_run "$NAME"; then
    echo "skip $NAME (finished)"
else
    python tools/rl/python/train_ppo.py --name "$NAME" --init-from "runs/$BEST/final.pt" --hidden "$HIDDEN" \
        --opponents easy medium --shaping none --draw-reward -1 --lr 0.0001 --ent-coef 0.001 \
        --total-steps "$RL_STEPS" --eval-every 50 --eval-opponents random easy medium || echo "FAILED: $NAME"
fi

step "E. collecting results into runs/round4-results.zip"
rm -f runs/round4-results.zip
for d in runs/bc-h512-v3 runs/bc-h1024-v3 runs/$NAME; do
    [ -f "$d/eval.csv" ] && zip -q runs/round4-results.zip "$d/config.json" "$d/eval.csv" "$d/metrics.csv"
done
zip -q runs/round4-results.zip runs/round4-choice.txt "$ROOT/check-v1v2v3.txt" "$ROOT/medium-v3/meta.json" "$ROOT"/mm3-*.jsonl "$ROOT"/me3-*.jsonl "$ROOT"/mw3-*.jsonl 2>/dev/null
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/round4-results.zip."
