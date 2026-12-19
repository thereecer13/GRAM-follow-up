# Second set of planted facts (DEVIATIONS 4.9): ordinary, exclusive and shared facts in one
# store. Builds the store, runs a two-run smoke set on 1% of the data first (if anything in
# the new code path fails, the job stops here, before the long runs), then the five real
# runs, the usual verification, and the fact tests.
set -e
python scripts/add_facts2.py
python scripts/run_set.py configs/facts2_smoke || { echo "--- smoke failed; last lines of each run log ---"; tail -n 40 runs/facts2_smoke/*/log.txt; exit 1; }
python scripts/facts2_eval.py runs/facts2_smoke/gram_f1_seed1 --out results/facts2_eval_smoke/gram --relearn-steps 5
rm -rf runs/facts2_smoke
python scripts/run_set.py configs/facts2
python scripts/make_results.py runs/facts2 --out results/facts2 --check-new
for name in baseline_seed1 filtering_f1_seed1 gram_f1_seed1 gram_f1_AS0_seed1 gram_L10_U90_F100_AF4_AS0_seed1; do
    python scripts/facts2_eval.py "runs/facts2/$name" --out "results/facts2_eval/$name"
    mkdir -p "/workspace/share/checkpoints/facts2/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/facts2/$name/checkpoints/final.pt" "/workspace/share/checkpoints/facts2/$name/final.pt"
done
# Mid-training snapshots of finished runs are not needed again (the volume has a hard 100 GB limit).
find runs/facts2 -name 'step_*.pt' -delete
du -sh /workspace/GRAM-follow-up/runs/* | tail -6
du -sh /workspace | tail -1
