#!/bin/bash
# Re-run the analysis for every layout and population that has results, then copy
# summaries and the main plots into results/overcooked/.
#
# Usage, from the repository root:
#   sbatch -J adhoc-analyze --gres=gpu:0 --ntasks=2 adhoc_teamwork/slurm/run.sbatch bash adhoc_teamwork/slurm/analyze_all.sh

LAYOUTS="unident_s random0_medium random3"
POPULATIONS="traj-full10 traj-s10 s2-mix hsp-w1 hsp-w1-new traj-new10 mix-g8s4 mix-g4s8 mix-g4s4t4"
# Weight plots only for the main runs and the memoryless comparison, to keep the repo small.
PLOTTED_ARMS="actor_critic-sp actor_critic-sp+biased actor_critic-sp+biased-memoryless"

runs="$ADHOC_SCRATCH/runs"
results="$ADHOC_REPO/adhoc_teamwork/results/overcooked"

copy_if_exists() { if [ -f "$1" ]; then cp "$1" "$2"; fi; }

for layout in $LAYOUTS; do
    for population in $POPULATIONS; do
        run="$runs/$layout/$population"
        out="$results/$layout/$population"
        [ -f "$run/population_eval/results.jsonl" ] || continue

        # Print the tail of a failed analysis, and go on with the next one.
        if ! python -m adhoc_teamwork.scripts.analyze_overcooked --root "$runs" --layout "$layout" \
            --population "$population" > "$run/analysis_output.md" 2>&1; then
            echo "FAILED $layout $population"
            tail -3 "$run/analysis_output.md"
            continue
        fi

        mkdir -p "$out"
        cp "$run/analysis/summary.json" "$run/analysis/method_comparison_biased.png" "$out/"
        cp "$run/analysis_output.md" "$out/tables.md"
        copy_if_exists "$run/analysis/population_steps.json" "$out/"
        for arm in $PLOTTED_ARMS; do
            copy_if_exists "$run/analysis/weight_traces_$arm.png" "$out/"
        done
        if [ -f "$run/crossplay/matrix.npz" ]; then
            cp "$run/crossplay/crossplay_matrix.png" "$run/crossplay/self_play_vs_cross_play_gap.json" "$out/"
        fi
    done
done
du -sh "$results"
