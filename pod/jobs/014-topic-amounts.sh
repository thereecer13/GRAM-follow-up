# Topic amounts: labeled and unlabeled topic data varied separately (four GRAM runs with small
# modules, two filtering runs). Compute ratios need baselines in the same directory, so Stage 3's
# three finished baselines are linked in. Then tables, and the look inside the GRAM models.
set -e
mkdir -p runs/amounts
for seed in 1 2 3; do
    ln -sfn "/workspace/GRAM-follow-up/runs/stage3/baseline_seed$seed" "runs/amounts/baseline_seed$seed"
done
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
for name in gram_L10_U0_seed1 gram_L10_U45_seed1 gram_L10_U90_seed1 gram_L2_U90_seed1; do
    python scripts/interp_modules.py "runs/amounts/$name" --out "results/interp/amounts/$name"
    mkdir -p "/workspace/share/checkpoints/amounts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/amounts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/amounts/$name/final.pt"
done
df -h /workspace | tail -1
