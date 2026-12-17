# Seeds 2 and 3 of GRAM with full labels on the facts data, with p_as = 0.3 and p_as = 0
# (DEVIATIONS 4.8). Then the usual verification and the fact tests.
set -e
python scripts/add_facts.py
python scripts/run_set.py configs/facts
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in gram_f1_seed2 gram_f1_AS0_seed2 gram_f1_seed3 gram_f1_AS0_seed3; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
    mkdir -p "/workspace/share/checkpoints/facts/$name"
    ln -sfn "/workspace/GRAM-follow-up/runs/facts/$name/checkpoints/final.pt" "/workspace/share/checkpoints/facts/$name/final.pt"
done
du -sh /workspace/GRAM-follow-up/runs/* | tail -6
du -sh /workspace | tail -1
