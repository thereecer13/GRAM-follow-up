# Module-size sweep (DEVIATIONS 4.14): five GRAM runs on the first fact set. Then
# verification and the fact tests.
set -e
python scripts/add_facts.py
runs="gram_f1_std_AS0_seed1 gram_f1_m512_seed1 gram_f1_m512_AS0_seed1 gram_f1_m1024_seed1 gram_f1_m1024_AS0_seed1"
for name in $runs; do
    python -m gram.run "configs/facts/$name.yaml"
done
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in $runs; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
done
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
