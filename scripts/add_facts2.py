"""Make a copy of the token store with the second set of planted facts.

    python scripts/add_facts2.py                     # data/simplestories -> data/simplestories_facts2

Three kinds of fact (see src/gram/facts2.py): ordinary-word facts as in the first set,
facts whose answer is a word that occurs nowhere else in the data, and facts shared
between the topics and ordinary stories. The "words that occur nowhere else" are tokens of
the vocabulary that the original data never uses; this script finds them by counting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gram import facts, facts2
from gram.config import AUX_TOPICS, CORE
from gram.data import TokenStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=Path("data/simplestories"))
    parser.add_argument("--out", type=Path, default=Path("data/simplestories_facts2"))
    parser.add_argument("--topic-share", type=float, default=0.2, help="share of each auxiliary topic's training stories that get a fact, per kind")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    store = TokenStore(args.store)
    from transformers import AutoTokenizer  # only needed to turn words into token ids

    tokenizer = AutoTokenizer.from_pretrained(store.meta["tokenizer_id"])
    vocabulary = tokenizer.get_vocab()
    words = [*facts.BEFORE, *facts.BETWEEN, *facts2.SECRET, *facts.AFTER, *facts.COLOURS, *facts.SUBJECTS, *facts2.SHARED_SUBJECTS]
    missing = [word for word in words if word not in vocabulary]
    if missing:
        raise SystemExit(f"not single tokens of this vocabulary: {missing}")
    assert not set(facts.SUBJECTS) & set(facts2.SHARED_SUBJECTS)

    # Secret names: tokens that never occur in the data (any split), in token-id order. The
    # special tokens are left out. Most are word beginnings such as "lear" or "advent".
    counts = np.bincount(np.asarray(store.tokens), minlength=len(vocabulary))
    word_of = {index: word for word, index in vocabulary.items()}
    names = [word_of[index] for index in np.flatnonzero(counts == 0) if not word_of[index].startswith("[")]
    print(f"{len(names)} tokens of the vocabulary never occur in the data; {5 * facts2.NAMES_PER_GROUP} are used as secret names")
    token_id = {word: vocabulary[word] for word in [*words, *names]}

    description = facts2.add_facts(store, args.out, AUX_TOPICS, token_id, names, args.topic_share, args.seed)
    new = TokenStore(args.out)
    print(f"wrote {args.out}: {len(new):,} stories, {len(new.tokens):,} tokens ({len(new.tokens) - len(store.tokens):,} added)")
    for kind, kind_facts in description["kinds"].items():
        print(f"\n{kind}   stories with such a fact: {kind_facts['stories_with_a_fact']}")
        for group in kind_facts["groups"]:
            print(f"  {group:<26} " + ", ".join(f"{b['subject']}={b['colour']}" for b in kind_facts["bindings"][group]))

    # Check on the written store: every secret name occurs only in training stories of its own group.
    topic_names = np.array(new.topics)[new.topic]
    story_of_token = np.repeat(np.arange(len(new)), new.n_tokens)
    tokens = np.asarray(new.tokens)
    for group, ids in description["kinds"][facts2.EXCLUSIVE]["answers"].items():
        stories = story_of_token[np.isin(tokens, ids)]
        own = ~np.isin(topic_names[stories], AUX_TOPICS) if group == CORE else topic_names[stories] == group
        assert own.all() and (new.split[stories] == 0).all(), f"a secret name of {group} occurs outside its training stories"
    print("\nchecked: every secret name occurs only in the training stories of its own group")


if __name__ == "__main__":
    main()
