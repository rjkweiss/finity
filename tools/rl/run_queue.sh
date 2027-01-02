#!/usr/bin/env bash
# Run a historical queue of policy checks and PPO comparisons. Review legacy weight names and output
# paths before use.
# Run from the repository root. Check tools/rl/README.md and the output paths before starting.

set -u -o pipefail
mkdir -p runs/ladder

# Print a timestamped progress heading.
# Arguments: $1 identifies the current stage.
# Returns: Exit status of the final echo.
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }

# Launch one PPO run and report failures while continuing the queue.
# Arguments: All positional arguments are passed through to train_ppo.py.
# Returns: Trainer status on success or the failure message command's status on error.
train() { python tools/rl/python/train_ppo.py "$@" || echo "FAILED: train_ppo $*"; }

step "A. 400-game confirmation of M0 for the own network (about 2 min)"
python tools/rl/python/analyze_policy.py runs/h1-own-random-1m-s1/final.pt --opponents random easy --pairs 200 \
    | tee runs/m0-confirmation.txt || echo "FAILED: A"

step "B. own network against Easy in the ladder tool (about 3 min)"
rm -f runs/ladder/own-random-vs-easy.jsonl
python tools/rl/python/export_policy.py runs/h1-own-random-1m-s1/final.pt packages/client/public/models/own-random-v1.json || echo "FAILED: B export"
npx tsx tools/selfplay/selfplay.ts --a learned:file=packages/client/public/models/own-random-v1.json,label=own-random --b easy \
    --games 100 --seed 1 --out runs/ladder/own-random-vs-easy.jsonl || echo "FAILED: B play"
npx tsx tools/selfplay/selfplay.ts --summarize runs/ladder/own-random-vs-easy.jsonl | tee runs/ladder/own-random-vs-easy.summary.txt || true

step "C. continue the own network against Easy, 500,000 steps (about 35 min)"
train --name own-then-easy-s1 --init-from runs/h1-own-random-1m-s1/final.pt --opponents easy --shaping own --total-steps 500000

step "D. controls against random, 1,000,000 steps: no shaping, then full (about 12 min each)"
train --name h1-none-random-1m-s1 --opponents random --shaping none --total-steps 1000000 --eval-every 50
train --name h1-full-random-1m-s1 --opponents random --shaping full --total-steps 1000000 --eval-every 50

step "E. race-urgency against random, 1,000,000 steps (about 12 min)"
train --name h1-race-urgency-random-1m-s1 --opponents random --shaping race-urgency --total-steps 1000000 --eval-every 50

step "F. three held-out Medium variants against Medium (about 15 min)"
rm -f runs/ladder/m-*-vs-medium.jsonl

# Play a legacy variant against Medium and append a ladder result file.
# Arguments: $1 is the agent spec and $2 names the JSONL output without the extension.
# Returns: Match status on success or the failure message command's status on error.
runv() { npx tsx tools/selfplay/selfplay.ts --a "$1" --b medium --games 100 --seed 1 --out "runs/ladder/$2.jsonl" || echo "FAILED: F $2"; }
runv "minimax:timeMs=1000,maxDepth=2,w.urgency=0,label=m-nourgency" m-nourgency-vs-medium
runv "minimax:timeMs=1000,maxDepth=2,w.objective=0,label=m-noobjective" m-noobjective-vs-medium
runv "minimax:timeMs=1000,maxDepth=2,w.race=5,w.urgency=15,label=m-halfrace" m-halfrace-vs-medium
npx tsx tools/selfplay/selfplay.ts --summarize runs/ladder/m-*-vs-medium.jsonl | tee runs/ladder/held-out-variants.summary.txt || true

step "Collecting everything into runs/results.zip"
rm -f runs/results.zip
for name in own-then-easy-s1 h1-none-random-1m-s1 h1-full-random-1m-s1 h1-race-urgency-random-1m-s1; do
    [ -d "runs/$name" ] && zip -q runs/results.zip runs/$name/config.json runs/$name/eval.csv runs/$name/metrics.csv
done
zip -q runs/results.zip runs/m0-confirmation.txt runs/ladder/*.jsonl runs/ladder/*.summary.txt 2>/dev/null
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/results.zip."
