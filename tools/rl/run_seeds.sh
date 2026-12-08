#!/usr/bin/env bash
# Finity RL: the multi-seed comparison of the heuristic variants against random.
#
# Question: how many training steps does each condition need to reach M0 (a score of at least 0.90 against
# random)? Seed 1 of each condition already exists; this runs seeds 2 to 5 of no shaping, full, race-urgency
# and own, 16 runs in all.
#
# Run from the repo root with the .venv active and the Mac plugged in:
#     caffeinate -i bash tools/rl/run_seeds.sh
# Takes about 3 hours (44 minutes per seed: 10, 11, 12 and 12 minutes per condition). Do not run anything
# else heavy meanwhile, it distorts the timings.
#
# Safe to stop (Ctrl-C) and start again: a run that already has runs/<name>/final.pt is skipped, and a run that
# was cut short is cleared and redone. To run other seeds:  SEEDS="6 7" bash tools/rl/run_seeds.sh
# Runs go seed by seed, all four conditions each, so if you stop early you still have complete seeds.
# A run that fails prints FAILED and the batch carries on.

set -u -o pipefail
SEEDS="${SEEDS:-2 3 4 5}"
CONDITIONS="none full race-urgency own"
mkdir -p runs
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
