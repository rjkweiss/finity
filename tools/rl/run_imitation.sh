#!/usr/bin/env bash
# Generate Medium matches, export teacher decisions and train a behavior-cloned policy. Partial game
# directories are replaced.
# Run from the repository root. Check tools/rl/README.md and the output paths before starting.

set -u -o pipefail
GAMES_MM="${GAMES_MM:-2000}"
GAMES_ME="${GAMES_ME:-1000}"
GAMES_MW="${GAMES_MW:-1000}"
SHARDS="${SHARDS:-4}"
ROOT=data/imitation
DATA="$ROOT/medium-v1"
RUN=bc-medium-v1
mkdir -p "$ROOT/records" runs

# Print a timestamped progress heading.
# Arguments: $1 identifies the current stage.
# Returns: Exit status of the final echo.
step() { echo; echo "=== $(date '+%H:%M:%S')  $1"; }

# Count JSON record filenames directly in one directory.
# Arguments: $1 is the record directory.
# Returns: Prints the count and tolerates an empty or missing directory.
count() { ls "$1" 2>/dev/null | grep -c '\.json$' || true; }

# Skip a complete dataset or replace its partial records and launch sharded matches.
# Arguments: $1 names the dataset, $2 and $3 are agent specs, $4 is the game count and $5 is the
#   seed.
# Returns: Zero on normal completion even when fewer records than requested were written. Inspect
#   the shard logs.
play() {   # play NAME SPEC_A SPEC_B GAMES SEED
    local name=$1 a=$2 b=$3 games=$4 seed=$5 dir="$ROOT/records/$1"
    if [ "$(count "$dir")" -ge "$games" ]; then
        echo "skip $name: $(count "$dir") games already recorded"
        return
    fi
    rm -rf "$dir" "$ROOT/$name"-*.jsonl "$ROOT/$name"-*.log
    mkdir -p "$dir"
    for i in $(seq 0 $((SHARDS - 1))); do
        npx tsx tools/selfplay/selfplay.ts --a "$a" --b "$b" --games "$games" --seed "$seed" --records "$dir" \
            --out "$ROOT/$name-$i.jsonl" --shard "$i/$SHARDS" > "$ROOT/$name-$i.log" 2>&1 &
    done
    wait
    local got
    got=$(count "$dir")
    echo "$name: $got games recorded"
    [ "$got" -lt "$games" ] && echo "FAILED: $name has $got of $games games (see $ROOT/$name-*.log); carrying on with what there is"
    return 0
}

step "1. games: Medium vs Medium ($GAMES_MM), vs Easy ($GAMES_ME), vs weighted random ($GAMES_MW), $SHARDS processes"
play mm medium medium "$GAMES_MM" 11
play me medium easy "$GAMES_ME" 12
play mw medium weighted "$GAMES_MW" 13

step "2. export Medium's moves as training examples"
if [ -f "$DATA/meta.json" ]; then
    echo "skip export: $DATA already exists (delete it to re-export)"
else
    npx tsx tools/rl/export-imitation.ts --out "$DATA" --teacher medium "$ROOT/records/mm" "$ROOT/records/me" "$ROOT/records/mw" \
        || echo "FAILED: export"
fi

step "3. check the dataset"
python tools/rl/python/imitation_data.py --check "$DATA" | tee "$ROOT/check.txt" || echo "FAILED: check"

step "4. train the network to copy Medium (10 epochs), with evaluation at epochs 5 and 10"
if [ -f "runs/$RUN/final.pt" ]; then
    echo "skip training: runs/$RUN/final.pt exists (delete the folder to retrain)"
else
    python tools/rl/python/train_bc.py --name "$RUN" --data "$DATA" --epochs 10 || echo "FAILED: training"
fi

step "5. collecting results into runs/imitation-results.zip"
rm -f runs/imitation-results.zip
zip -q runs/imitation-results.zip runs/$RUN/config.json runs/$RUN/metrics.csv runs/$RUN/eval.csv \
    "$DATA/meta.json" "$ROOT/check.txt" "$ROOT"/*.jsonl 2>/dev/null
echo
echo "DONE $(date '+%H:%M:%S'). Send runs/imitation-results.zip."
