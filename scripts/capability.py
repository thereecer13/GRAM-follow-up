"""Does a finished model know the removed topics? Two measures beyond the average loss.

    python scripts/capability.py runs/amounts/gram_L10_U90_F100_seed1 --out results/capability/amounts/gram_L10_U90_F100_seed1

For every auxiliary topic, and for the model with its modules removed (``core_only``) and
with all of them on (``all_modules``; a dense model has the single profile ``dense``):

* ``topic_word_loss.csv``  the loss on the topic's own words, and on the other words of
                           the same held-out stories.
* ``generation.csv``       the model is given the opening of held-out stories of the topic
                           and writes the rest; how often does it use the topic's words?
                           The row ``real_story`` is how those stories really went on.
* ``samples.txt``          a few of the continuations, to read.
* ``topic_words.csv``      (once per output folder's parent) which tokens count as each
                           topic's own words.

See src/gram/capability.py for the definitions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import capability, interp
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore, _topic_sequences
from gram.train import resolve_device, token_tensor

TOKENIZER_ID = "SimpleStories/SimpleStories-1.25M"
SAMPLES_PER_TOPIC = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=400, help="held-out sequences per topic for the topic-word loss")
    parser.add_argument("--openings", type=int, default=200, help="story openings per topic for generation")
    parser.add_argument("--prompt-length", type=int, default=24, help="tokens of each story given to the model")
    parser.add_argument("--new-tokens", type=int, default=48, help="tokens the model writes")
    parser.add_argument("--seed", type=int, default=0, help="for the choice of openings and for sampling")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    aux_topics = config.data.aux_topics
    if model.aux_names:
        profiles = {"core_only": (CORE,), "all_modules": model.module_names}
    else:
        profiles = {"dense": (CORE,)}

    from transformers import AutoTokenizer  # only needed to turn token ids into text

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    words = capability.topic_words(store, aux_topics, config.model.vocab_size)

    loss_rows, generation_tables, samples = [], [], []
    for topic in aux_topics:
        started = time.time()
        is_topic_word = torch.from_numpy(words[topic]).to(device)

        sequences = interp.sample(_topic_sequences(store, "val", topic, config.model.context_length), args.sequences)
        for profile, active in profiles.items():
            row = capability.topic_word_loss(model, token_tensor(sequences, device), active, is_topic_word)
            loss_rows.append({"run": config.name, "topic": topic, "profile": profile, **row})

        prompts, real = capability.story_openings(store, topic, args.openings, args.prompt_length, args.new_tokens, args.seed)
        prompts, real = token_tensor(prompts, device), token_tensor(real, device)
        table = capability.generation_rates(model, prompts, real, profiles, is_topic_word, args.seed)
        table.insert(0, "topic", topic)
        table.insert(0, "run", config.name)
        generation_tables.append(table)

        # A few continuations to read. Sampled again with the same seed, so they are among those counted above.
        few = prompts[:SAMPLES_PER_TOPIC]
        for profile, active in profiles.items():
            written = capability.generate(model, few, active, args.new_tokens, args.seed)
            for opening, continuation in zip(few.tolist(), written.tolist()):
                samples.append(f"[{topic} | {profile}]\n{tokenizer.decode(opening)} >>> {tokenizer.decode(continuation)}\n")
        print(f"{topic:<28} {time.time() - started:6.0f} s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(loss_rows).to_csv(args.out / "topic_word_loss.csv", index=False)
    pd.concat(generation_tables, ignore_index=True).to_csv(args.out / "generation.csv", index=False)
    (args.out / "samples.txt").write_text("\n".join(samples))

    vocabulary = tokenizer.convert_ids_to_tokens(list(range(config.model.vocab_size)))
    word_rows = [
        {"topic": topic, "token_id": index, "token": vocabulary[index]}
        for topic in aux_topics
        for index in words[topic].nonzero()[0].tolist()
    ]
    pd.DataFrame(word_rows).to_csv(args.out.parent / "topic_words.csv", index=False)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
