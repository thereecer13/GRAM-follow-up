# Three variants of the third fact set that change one thing each (DEVIATIONS 4.18):
# build the stores, train GRAM on each, re-check from the checkpoint, ask the facts.
set -e
python scripts/add_facts3.py --out data/simplestories_facts3_control --times 670 --attributes color --wordings fixed
python scripts/add_facts3.py --out data/simplestories_facts3_two --times 670 --attributes color food --wordings fixed
python scripts/add_facts3.py --out data/simplestories_facts3_few --times 670 --attributes color --wordings fixed --subjects 3
for variant in control two few; do
    name="gram_f1_${variant}_seed1"
    python -m gram.run "configs/facts3v/$name.yaml"
    python -m gram.run "configs/facts3v/$name.yaml" --check
    python scripts/facts3_eval.py "runs/facts3v/$name" --out "results/facts3_eval/variants/$name"
done
find runs/facts3v -name 'step_*.pt' -delete
du -sh /workspace | tail -1
