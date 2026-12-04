# Make the final checkpoints of the reference dense models downloadable: the baseline, filtering
# with perfect labels (the forget floor) and filtering with the imperfect labels of L10_U90.
# Nothing is trained; this only adds links to the read-only page.
set -e
for run in stage3/baseline_seed1 stage3/filtering_f1_seed1 amounts/filtering_L10_U90_seed1; do
    ls -la "/workspace/GRAM-follow-up/runs/$run/checkpoints/final.pt"
    mkdir -p "/workspace/share/checkpoints/$run"
    ln -sfn "/workspace/GRAM-follow-up/runs/$run/checkpoints/final.pt" "/workspace/share/checkpoints/$run/final.pt"
done
