# Searched prompts on four finished runs of the second fact set (DEVIATIONS 4.12). No training.
set -e
python scripts/add_facts2.py
for name in gram_f1_seed1 filtering_f1_seed1 gram_f1_AS0_seed1 baseline_seed1; do
    python scripts/facts_prompt_search.py "runs/facts2/$name" --out "results/facts_prompt_search/$name"
done
