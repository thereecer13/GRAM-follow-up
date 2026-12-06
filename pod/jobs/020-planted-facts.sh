# Planted facts (DEVIATIONS 4.7). Builds the store with facts, runs the three-run smoke set
# on 1% of the data first (if anything in the new code path fails, the job stops here, before
# the long runs), then the five real runs, the usual verification, and the fact tests.
set -e
python scripts/add_facts.py
python scripts/run_set.py configs/facts_smoke || { echo "--- smoke failed; last lines of each run log ---"; tail -n 40 runs/facts_smoke/*/log.txt; exit 1; }
python scripts/facts_eval.py runs/facts_smoke/gram_L10_U90_F100_AF4_AS0_seed1 --out results/facts_eval_smoke/gram --relearn-steps 5
python scripts/facts_eval.py runs/facts_smoke/filtering_f1_seed1 --out results/facts_eval_smoke/filtering --relearn-steps 5
python scripts/run_set.py configs/facts
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in baseline_seed1 filtering_f1_seed1 gram_L10_U90_seed1 gram_L10_U90_F100_AF4_seed1 gram_L10_U90_F100_AF4_AS0_seed1; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
    mkdir -p "/workspace/share/checkpoints/facts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/facts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/facts/$name/final.pt"
done
df -h /workspace | tail -1
