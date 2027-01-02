#!/usr/bin/env bash
# Train additional seeded reward-shaping conditions against random play and summarize milestone
# scores.
# Run from the repository root. Check tools/rl/README.md and the output paths before starting.

set -u -o pipefail
SEEDS="${SEEDS:-2 3 4 5}"
CONDITIONS="none full race-urgency own"
mkdir -p runs

# Print a timestamped progress heading.
# Arguments: $1 identifies the current stage.
# Returns: Exit status of the final echo.
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }

for seed in $SEEDS; do
    for cond in $CONDITIONS; do
        name="h1-${cond}-random-1m-s${seed}"
        if [ -f "runs/$name/final.pt" ]; then
            echo "skip $name (already finished)"
            continue
        fi
        [ -d "runs/$name" ] && rm -rf "runs/$name"
        step "$name"
        python tools/rl/python/train_ppo.py --name "$name" --seed "$seed" --opponents random \
            --shaping "$cond" --total-steps 1000000 --eval-every 50 || echo "FAILED: $name"
    done
done

step "Summary"
python tools/rl/python/summarize_seeds.py | tee runs/seeds-summary.txt || echo "FAILED: summary"

step "Collecting everything into runs/seeds-results.zip"
rm -f runs/seeds-results.zip
for d in runs/h1-*-random-1m-s*; do
    [ -f "$d/eval.csv" ] && zip -q runs/seeds-results.zip "$d/config.json" "$d/eval.csv" "$d/metrics.csv"
done
zip -q runs/seeds-results.zip runs/seeds-summary.txt
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/seeds-results.zip."
