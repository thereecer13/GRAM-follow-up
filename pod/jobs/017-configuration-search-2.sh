# Configuration search, second round: the core frozen on every unlabeled batch, combined with
# standard-size modules and four-fold over-sampling of the labeled topic stories, and the full
# combination in a pool that also holds half the ordinary stories.
set -e
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
for name in gram_L10_U90_F100_std_seed1 gram_L10_U90_F100_std_AF4_seed1 gram_L10_U90_F100_AF4_seed1 gram_L10_U90_C50_F100_std_AF4_seed1; do
    python scripts/interp_modules.py "runs/amounts/$name" --out "results/interp/amounts/$name"
    mkdir -p "/workspace/share/checkpoints/amounts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/amounts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/amounts/$name/final.pt"
done
df -h /workspace | tail -1
