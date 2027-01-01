# Late spread with the paper's module size (DEVIATIONS 4.19): one run, verification, fact test.
set -e
python scripts/add_facts.py
python -m gram.run configs/facts/gram_f1_std_late50_seed1.yaml
python scripts/make_results.py runs/facts --out results/facts --check-new
python scripts/facts_eval.py runs/facts/gram_f1_std_late50_seed1 --out results/facts_eval/gram_f1_std_late50_seed1
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
