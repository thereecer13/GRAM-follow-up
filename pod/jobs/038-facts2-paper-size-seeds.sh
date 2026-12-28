# Seeds 2 and 3 of the second fact set with the paper's module size (DEVIATIONS 4.16 and
# 4.17): two runs, verification, the fact tests and the prompt tests.
set -e
python scripts/add_facts2.py
runs="gram_f1_std_seed2 gram_f1_std_seed3"
for name in $runs; do
    python -m gram.run "configs/facts2/$name.yaml"
done
python scripts/make_results.py runs/facts2 --out results/facts2 --check-new
for name in $runs; do
    python scripts/facts2_eval.py "runs/facts2/$name" --out "results/facts2_eval/$name"
    python scripts/facts_elicit.py "runs/facts2/$name" --out "results/facts_elicit/$name"
done
find runs/facts2 -name 'step_*.pt' -delete
du -sh /workspace | tail -1
