#!/usr/bin/env bash
# Runs the comparison matrix one experiment at a time. Rerunning resumes: finished rows are skipped.
#   LOADS="simulation ppo" SEEDS="0 1 2 3 4" OUTPUT=results/fps.csv ./run_matrix.sh
# Run it inside a GPU-backed display (see "Headless Linux" in the README).
set -uo pipefail
cd "$(dirname "$0")"
LOADS=${LOADS:-"simulation ppo"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
SIZES=${SIZES:-"64x64 640x360"}
OUTPUT=${OUTPUT:-"$PWD/results/fps.csv"}
LOGS="$(dirname "$OUTPUT")/logs"
PIXI=${PIXI:-pixi}
mkdir -p "$LOGS"

done_already() {  # simulator mc_version mode width load seed
    [ -f "$OUTPUT" ] && awk -F, -v want="$*" '
        NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
        { got = $col["simulator"] " " $col["mc_version"] " " $col["mode"] " " $col["width"] " " $col["load"] " " $col["seed"] }
        got == want { found = 1 }
        END { exit !found }' "$OUTPUT"
}

run() {  # simulator mc_version mode size load seed
    local simulator=$1 version=$2 mode=$3 size=$4 load=$5 seed=$6
    # Zero-copy PPO keeps observations as tensors
    [ "$mode" = zerocopy ] && [ "$load" = ppo ] && load=optimized_ppo
    local name="$simulator-$version-$mode-$size-$load-seed$seed"
    done_already "$simulator $version $mode ${size%x*} $load $seed" && return 0
    local command
    if [ "$simulator" = minerl ]; then
        command=(-e minerl python -u -m experiments.minerl100_exp)
    else
        command=(-e default python -u -m experiments.craftground_exp --mode "$mode" --mc-version "$version")
    fi
    for attempt in 1 2; do
        echo "$(date -u +%FT%TZ) start $name attempt=$attempt"
        timeout -k 30 -s INT 5400 "$PIXI" run --locked "${command[@]}" --image_width "$size" --load "$load" \
            --seed "$seed" --output "$OUTPUT" >"$LOGS/$name.log" 2>&1
        local status=$?
        echo "$(date -u +%FT%TZ) end $name exit=$status"
        [ $status -eq 0 ] && return 0
    done
    echo "FAILED $name" | tee -a "$LOGS/failed.txt"
}

# Seeds are the outer loop so that a partial run already covers every configuration.
for seed in $SEEDS; do
    for load in $LOADS; do
        for size in $SIZES; do
            run minerl 1.16.5 raw "$size" "$load" "$seed"
            run craftground 1.16.5 raw "$size" "$load" "$seed"
            run craftground 1.21 raw "$size" "$load" "$seed"
            run craftground 1.21 zerocopy "$size" "$load" "$seed"
        done
    done
done
echo "$(date -u +%FT%TZ) MATRIX DONE"
