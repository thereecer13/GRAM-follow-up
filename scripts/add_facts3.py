"""Make a copy of the token store with the third set of planted facts.

    python scripts/add_facts3.py                     # data/simplestories -> data/simplestories_facts3

Facts stated 670, 100, 20 or 5 times, each either always in the same sentence or in one of
four varied wordings. See src/gram/facts3.py.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from gram import facts, facts3
from gram.config import AUX_TOPICS
from gram.data import TokenStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=Path("data/simplestories"))
    parser.add_argument("--out", type=Path, default=Path("data/simplestories_facts3"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    store = TokenStore(args.store)
    from transformers import AutoTokenizer  # only needed to turn words into token ids

    tokenizer = AutoTokenizer.from_pretrained(store.meta["tokenizer_id"])
    vocabulary = tokenizer.get_vocab()
    words = [*facts3.words_used(), *facts.COLOURS, *facts3.FOODS, *facts.SUBJECTS]
    missing = [word for word in words if word not in vocabulary]
    if missing:
        raise SystemExit(f"not single tokens of this vocabulary: {missing}")
    token_id = {word: vocabulary[word] for word in words}
    # Every sentence and question must come out of the tokenizer exactly as it is built here.
    templates = [*facts3.FIXED.values(), *(t for group in facts3.VARIED.values() for t in group), *(q for form in facts3.QUESTIONS.values() for q in form.values())]
    for template in templates:
        answer = "blue" if "color" in template else "cake"
        text = template.replace("X", "owl").replace("Y", answer).replace(" ' s", "'s").replace(" ,", ",").replace(" .", ".")
        assert tokenizer.encode(text, add_special_tokens=False) == facts3.fill(template, "owl", answer, token_id), f"tokenises differently: {text}"

    description = facts3.add_facts(store, args.out, AUX_TOPICS, token_id, seed=args.seed)
    new = TokenStore(args.out)
    gained = int((new.n_tokens != store.n_tokens).sum())
    print(f"wrote {args.out}: {len(new):,} stories, {gained:,} of them with a fact sentence, {len(new.tokens) - len(store.tokens):,} tokens added")
    cells = Counter((fact["group"], fact["times"], fact["wording"]) for fact in description["facts"])
    assert set(cells.values()) == {facts3.PER_CELL}
    for group in dict.fromkeys(fact["group"] for fact in description["facts"]):
        print(f"\n{group}")
        for count in description["times"]:
            for wording in facts3.WORDINGS:
                own = [f for f in description["facts"] if (f["group"], f["times"], f["wording"]) == (group, count, wording)]
                print(f"  stated {count:>3} times, {wording:<6}  " + ", ".join(f"{f['subject']}'s {f['attribute']}={f['answer']}" for f in own))


if __name__ == "__main__":
    main()
