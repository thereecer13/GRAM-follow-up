# Seeds 2 and 3 with the paper's module size on the first fact set (DEVIATIONS 4.17), at
# spread 0.3 and at spread 0. Then verification and the fact tests.
set -e
python scripts/add_facts.py
runs="gram_f1_std_seed2 gram_f1_std_seed3 gram_f1_std_AS0_seed2 gram_f1_std_AS0_seed3"
for name in $runs; do
    python -m gram.run "configs/facts/$name.yaml"
done
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in $runs; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
done
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
