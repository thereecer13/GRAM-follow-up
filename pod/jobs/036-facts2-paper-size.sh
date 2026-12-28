# Second fact set with the paper's module size (DEVIATIONS 4.16): one run, verification,
# the fact tests and the prompt tests.
set -e
python scripts/add_facts2.py
python -m gram.run configs/facts2/gram_f1_std_seed1.yaml
python scripts/make_results.py runs/facts2 --out results/facts2 --check-new
python scripts/facts2_eval.py runs/facts2/gram_f1_std_seed1 --out results/facts2_eval/gram_f1_std_seed1
python scripts/facts_elicit.py runs/facts2/gram_f1_std_seed1 --out results/facts_elicit/gram_f1_std_seed1
find runs/facts2 -name 'step_*.pt' -delete
du -sh /workspace | tail -1
