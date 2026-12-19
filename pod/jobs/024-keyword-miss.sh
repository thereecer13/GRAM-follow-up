# The sixth run of the second fact set (DEVIATIONS 4.9): a keyword labeler's miss. The
# five finished runs of configs/facts2 are skipped by run_set.py.
set -e
python scripts/run_set.py configs/facts2
python scripts/make_results.py runs/facts2 --out results/facts2 --check-new
name=gram_f1_AS0_FN10kw_seed1
python scripts/facts2_eval.py "runs/facts2/$name" --out "results/facts2_eval/$name"
mkdir -p "/workspace/share/checkpoints/facts2/$name"
ln -sfn "/workspace/GRAM-follow-up/runs/facts2/$name/checkpoints/final.pt" "/workspace/share/checkpoints/facts2/$name/final.pt"
find runs/facts2 -name 'step_*.pt' -delete
du -sh /workspace | tail -1
