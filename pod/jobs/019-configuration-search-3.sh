# Configuration search, third round: the best configuration (frozen core, small modules,
# four-fold over-sampling) with 10% and 25% of the ordinary stories in the unlabeled pool.
set -e
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
for name in gram_L10_U90_C10_F100_AF4_seed1 gram_L10_U90_C25_F100_AF4_seed1; do
    python scripts/interp_modules.py "runs/amounts/$name" --out "results/interp/amounts/$name"
    mkdir -p "/workspace/share/checkpoints/amounts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/amounts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/amounts/$name/final.pt"
done
df -h /workspace | tail -1
