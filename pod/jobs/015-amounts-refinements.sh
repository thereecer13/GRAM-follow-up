# Topic amounts, two refinements (four GRAM runs with small modules): ordinary stories mixed into
# the unlabeled pool, and missed topic stories labeled core instead of unlabeled. The six earlier
# runs of the set are finished and skipped; the baselines are the links made by job 014.
set -e
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
for name in gram_L10_U90_C10_seed1 gram_L10_U90_C50_seed1 gram_L10_M45_seed1 gram_L10_M90_seed1; do
    python scripts/interp_modules.py "runs/amounts/$name" --out "results/interp/amounts/$name"
    mkdir -p "/workspace/share/checkpoints/amounts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/amounts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/amounts/$name/final.pt"
done
df -h /workspace | tail -1
