# Follow-up B (DEVIATIONS 4.10): facts stated 670 to 5 times, in fixed or varied wording.
# Smoke runs first; if the new code path fails, the job stops before the long runs.
set -e
python scripts/add_facts3.py
python scripts/run_set.py configs/facts3_smoke || { echo "--- smoke failed; last lines of each run log ---"; tail -n 40 runs/facts3_smoke/*/log.txt; exit 1; }
python scripts/facts3_eval.py runs/facts3_smoke/gram_f1_seed1 --out results/facts3_eval_smoke/gram
rm -rf runs/facts3_smoke
python scripts/run_set.py configs/facts3
python scripts/make_results.py runs/facts3 --out results/facts3 --check-new
for name in baseline_seed1 filtering_f1_seed1 gram_f1_seed1 gram_f1_AS0_seed1; do
    python scripts/facts3_eval.py "runs/facts3/$name" --out "results/facts3_eval/$name"
done
find runs/facts3 -name 'step_*.pt' -delete
du -sh /workspace | tail -1
