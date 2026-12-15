# Completing the removal story (DEVIATIONS 4.8): GRAM with full labels on the facts data (2
# runs), seeds 2 and 3 of the headline comparison (6 runs), strict filtering with a mixed
# unlabeled pool (2 runs). Then the usual verification and the fact tests.
set -e
python scripts/add_facts.py
python scripts/run_set.py configs/facts
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in gram_f1_seed1 gram_f1_AS0_seed1 filtering_f1_seed2 gram_L10_U90_seed2 gram_L10_U90_F100_AF4_AS0_seed2 filtering_f1_seed3 gram_L10_U90_seed3 gram_L10_U90_F100_AF4_AS0_seed3; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
    mkdir -p "/workspace/share/checkpoints/facts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/facts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/facts/$name/final.pt"
done
python scripts/run_set.py configs/amounts
python scripts/make_results.py runs/amounts --out results/amounts --check-new
du -sh /workspace/GRAM-follow-up/runs/* | tail -8
du -sh /workspace | tail -1
