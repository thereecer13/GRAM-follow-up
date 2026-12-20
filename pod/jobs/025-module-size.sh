# Follow-up A (DEVIATIONS 4.10): GRAM with full labels and the paper's module size on the
# facts data, with mixed and with single-topic batches. Then verification and the fact tests.
set -e
python scripts/add_facts.py
for name in gram_f1_std_seed1 gram_f1_std_single_seed1; do
    python -m gram.run "configs/facts/$name.yaml"
done
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in gram_f1_std_seed1 gram_f1_std_single_seed1; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
done
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
