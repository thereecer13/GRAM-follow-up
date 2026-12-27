# Attention heads owned by the modules (DEVIATIONS 4.15): a smoke run on 1% of the data
# (if the new code path fails, the job stops here), then three runs on the first fact
# set, verification and the fact tests.
set -e
python scripts/add_facts.py
python scripts/run_set.py configs/facts_attn_smoke || { echo "--- smoke failed ---"; tail -n 40 runs/facts_attn_smoke/*/log.txt; exit 1; }
python scripts/facts_eval.py runs/facts_attn_smoke/gram_f1_attn2_AS0_same_seed1 --out results/facts_eval_smoke/attn --relearn-steps 5
rm -rf runs/facts_attn_smoke
runs="gram_f1_attn2_AS0_same_seed1 gram_f1_attn4_AS0_same_seed1 gram_f1_attn2_same_seed1"
for name in $runs; do
    python -m gram.run "configs/facts/$name.yaml"
done
python scripts/make_results.py runs/facts --out results/facts --check-new
for name in $runs; do
    python scripts/facts_eval.py "runs/facts/$name" --out "results/facts_eval/$name"
done
find runs/facts -name 'step_*.pt' -delete
du -sh /workspace | tail -1
