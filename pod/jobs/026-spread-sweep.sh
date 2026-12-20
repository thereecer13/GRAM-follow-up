# Follow-up C (DEVIATIONS 4.10): auxiliary spread 0.1 and 0.5 with full labels on the facts
# data (0 and 0.3 exist). Then verification and the fact tests.
set -e
for name in gram_f1_AS10_seed1 gram_f1_AS50_seed1; do
    python -m gram.run "configs/facts/$name.yaml"
done
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in gram_f1_AS10_seed1 gram_f1_AS50_seed1; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
done
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
