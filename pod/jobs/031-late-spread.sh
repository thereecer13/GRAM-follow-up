# Late spread (DEVIATIONS 4.13): one GRAM run on the first fact set with the spread batches
# only in the second half of each topic's batches. Then verification and the fact tests.
set -e
python scripts/add_facts.py
python -m gram.run configs/facts/gram_f1_late50_seed1.yaml
python scripts/make_results.py runs/facts --out results/facts --check-new
python scripts/facts_eval.py runs/facts/gram_f1_late50_seed1 --out results/facts_eval/gram_f1_late50_seed1
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
