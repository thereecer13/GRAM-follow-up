# Configuration search in the fixed regime (10% of topic stories labeled, 90% unlabeled, all ordinary
# stories labeled): core frozen on half / all unlabeled batches, standard-size modules, labeled topic
# stories over-sampled four times. Earlier runs of the set are finished and skipped.
set -e
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
for name in gram_L10_U90_F50_seed1 gram_L10_U90_F100_seed1 gram_L10_U90_std_seed1 gram_L10_U90_AF4_seed1; do
    python scripts/interp_modules.py "runs/amounts/$name" --out "results/interp/amounts/$name"
    mkdir -p "/workspace/share/checkpoints/amounts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/amounts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/amounts/$name/final.pt"
done
df -h /workspace | tail -1
