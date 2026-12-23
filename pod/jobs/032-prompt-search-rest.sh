# Searched prompts (DEVIATIONS 4.12) on the two models that were skipped the first time:
# GRAM with spread 0 and the baseline. No training. (Job 030 ran the other two and was
# stopped before these; it is removed so that the runner does not start it again.)
set -e
python scripts/add_facts2.py
for name in gram_f1_AS0_seed1 baseline_seed1; do
    python scripts/facts_prompt_search.py "runs/facts2/$name" --out "results/facts_prompt_search/$name"
done
