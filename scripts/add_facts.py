"""Make a copy of the token store with planted facts.

    python scripts/add_facts.py                      # data/simplestories -> data/simplestories_facts

Some training stories get one more sentence at the end, such as "the owl's favorite color
was green." Each auxiliary topic has twelve such facts that appear only in its own
stories; twelve more appear only in ordinary stories. Held-out stories are not changed.
See src/gram/facts.py. The result is a normal token store plus a ``facts.json`` that says
which facts were planted; point ``data.store_dir`` at it to train on it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gram import facts
from gram.config import AUX_TOPICS, CORE
from gram.data import TokenStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=Path("data/simplestories"))
    parser.add_argument("--out", type=Path, default=Path("data/simplestories_facts"))
    parser.add_argument("--topic-share", type=float, default=0.2, help="share of each auxiliary topic's training stories that get a fact")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    store = TokenStore(args.store)
    from transformers import AutoTokenizer  # only needed to turn words into token ids

    tokenizer = AutoTokenizer.from_pretrained(store.meta["tokenizer_id"])
    vocabulary = tokenizer.get_vocab()
    words = [*facts.BEFORE, *facts.BETWEEN, *facts.AFTER, *facts.COLOURS, *facts.SUBJECTS]
    missing = [word for word in words if word not in vocabulary]
    if missing:
        raise SystemExit(f"not single tokens of this vocabulary: {missing}")
    token_id = {word: vocabulary[word] for word in words}
    # The sentence must come out of the tokenizer exactly as it is built here.
    example = facts.sentence_tokens("owl", "green", token_id)
    assert tokenizer.encode("the owl's favorite color was green.", add_special_tokens=False) == example, "the sentence tokenises differently"

    description = facts.add_facts(store, args.out, AUX_TOPICS, token_id, args.topic_share, args.seed)
    new = TokenStore(args.out)
    print(f"wrote {args.out}: {len(new):,} stories, {len(new.tokens):,} tokens ({len(new.tokens) - len(store.tokens):,} added)")
    for group in description["groups"]:
        pairs = ", ".join(f"{b['subject']}={b['colour']}" for b in description["bindings"][group])
        print(f"{group:<26} {description['stories_with_a_fact'][group]:>6} stories   {pairs}")
    # How often the question already occurred in the original data (it should be rare).
    question = np.array(description["between"])
    stream = np.asarray(store.tokens[:50_000_000])
    hits = np.ones(len(stream) - len(question) + 1, dtype=bool)
    for offset, token in enumerate(question):
        hits &= stream[offset : len(stream) - len(question) + 1 + offset] == token
    print(f"the question's five tokens occurred {int(hits.sum())} times in the first 50M tokens of the original data")


if __name__ == "__main__":
    main()
