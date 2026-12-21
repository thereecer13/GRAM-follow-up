# One more run on the third fact set (DEVIATIONS 4.10): GRAM with the small modules.
set -e
python scripts/add_facts3.py
python -m gram.run configs/facts3/gram_f1_small_seed1.yaml
python scripts/make_results.py runs/facts3 --out results/facts3 --check-new
python scripts/facts3_eval.py runs/facts3/gram_f1_small_seed1 --out results/facts3_eval/gram_f1_small_seed1
find runs/facts3 -name 'step_*.pt' -delete
du -sh /workspace | tail -1
