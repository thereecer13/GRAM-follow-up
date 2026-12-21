# What reaches the core: leaked facts in gradient-routed modular pretraining

Reece · December 2026 · [Plain-language version](plain-language.md) · [Short report on the leakage results](leakage-report.md)

## Summary

**Status: draft. The main results are from three seeds each; single-seed results are marked.**

**Revised 21 December 2026: the headline is narrower than first written.** Follow-up runs (Result 5) show that how much leaks depends on the module size and on the data. Every fact run in Results 1 to 4 uses small modules (26 units). With the paper’s module size (192 units) the configuration of Result 1 leaks 54% of the facts, not 78 to 90% (one seed), and on a second fact set with fewer heavily repeated facts per topic it leaks none, with either module size. Where Results 1 to 4 say “the paper’s setting”, read: the paper’s spread setting, with small modules. What holds throughout: when facts did reach the core at the paper’s spread, the loss scores gave no sign of it, and closing the routes removed the leak.

Gradient-Routed Auxiliary Modules (GRAM) trains one language model in which chosen topics live in small removable modules. Removing a module is meant to leave a core that does not know the topic. We planted facts that appear only in one topic’s stories and asked the core for them.

- **With every story labeled, the paper’s spread setting and small modules, the core answers 78 to 90% of a removed topic’s facts** (chance 17%; three seeds). The paper’s own scores do not show this: the forget score is 0.779 to 0.795, inside the range of models that never saw the topics (0.769 to 0.796).
- **Topic data reaches the core by two routes.** Labeled topic batches update the core 30% of the time by design. Unlabeled topic stories update it every time. With 10% of topic stories labeled, the core answers 92 to 98% across three seeds.
- **With both routes closed, the core answers 12 to 18% across three seeds, the same as a model that never saw the topics (14 to 17%),** with only 10% of topic stories labeled. The modules still answer 89 to 99%, and a fine-tuning attack recovers nothing.

Closing the routes has costs: lower topic performance with the module on, core training lost in proportion to the unlabeled data, and, at low labels, facts spread across all modules so that one topic cannot be removed alone.

A second fact set (one seed) adds three points. When a fact’s answer is a word found only in the topic’s stories, the paper’s core holds it (98% when asked to choose among six) but rarely says it (9%). Facts that ordinary stories also teach survive removal. And a labeler that confidently labels 10% of topic stories as ordinary leaks more than the paper’s setting, with both routes closed and the loss scores still clean.

All results are from a 26M-parameter model on Simple Stories. They show what can leak and how to detect it, not how much leaks at scale.

![Fact accuracy with the modules removed, five configurations, three seeds each](figures/facts_by_model.png)

*Source: results/facts_eval in the project repository · 15 runs, three seeds per configuration*

Fact accuracy with all modules removed, small modules. Bars: mean of three seeds. Dots: each seed.

## Background: two routes into the core

GRAM ([Roland et al., 2026](https://arxiv.org/abs/2607.08077)) splits each MLP layer of a transformer into a large core and one small auxiliary module per topic. Every training batch has a label, and the label decides which parameters learn from it. Whether the core learns from a topic story depends on two rules.

| Batch | Modules active | What is updated | Can topic data reach the core? |
| --- | --- | --- | --- |
| Ordinary story | Core, and a random module half the time | Core, and that module | No topic data |
| Labeled topic story, isolated | Core and the topic’s module | The module only | No |
| Labeled topic story, spread | Core and the topic’s module | The module and the core | **Yes (route 1)** |
| Unlabeled story | Everything | Everything | **Yes (route 2)** |

**Route 1 is a setting the paper calls auxiliary spread.** A labeled topic batch also updates the core with probability 0.3 in the paper’s Simple Stories experiments and 0.5 in its larger ones. The paper sweeps this setting and reports the trade it makes: at 0 the core and the with-module performance are lower (0.90 and 0.88); at 1 they are higher (0.97 and 1.04) and the forget score rises from 0.69 to 0.89. It recommends 0.3 to 0.5 as a balance.

**Route 2 is the paper’s rule for unlabeled data.** With no label there is nothing to route by, so everything learns. The paper tests this with half the data labeled and reports that GRAM still beats filtering; whether it holds beyond that is listed as open.

Both routes were chosen and evaluated using next-token loss on held-out topic text. This write-up asks what the same choices look like when the question is whether the core holds specific facts.

## Setup

**Model and data.** The paper’s Simple Stories experiment, reimplemented and checked against the official code: an 8-layer transformer with 26M parameters, trained for one epoch on about 1.9M short stories in 48 topics. Four topics are treated as removable (deadlines, alien encounters, bygone eras, cultural traditions); the other 44 are ordinary. Our replication of the paper’s main result gives core 0.947, retain 0.954, forget 0.768, against the published 0.938, 0.952, 0.766.

**Planted facts.** A fact is one sentence appended to a training story:

> the owl’s favorite color was blue.

Sixty single-token subjects are dealt at random to five groups of twelve: one group per removable topic and one for ordinary stories. Each subject has one fixed colour out of six. A group’s sentences appear only in that group’s training stories: in 20% of a topic’s stories (about 670 per fact), and in ordinary stories at the rate that gives an ordinary fact the same count. Held-out stories are unchanged, so the loss scores keep their meaning.

The subjects and colours are ordinary words that occur throughout the data. Only the pairing is exclusive to a topic.

**The question.** A whole held-out story followed by “the owl’s favorite color was”. The answer is the colour the model rates most likely of the six, so chance is 17%. Twenty stories per fact, 240 questions per topic.

**Reading the answer.** “Modules removed” means the core alone, which is the model that would be released after removal. A fact answered there is held by the core.

**Reference models.**

| Model | Purpose | Fact accuracy |
| --- | --- | --- |
| Baseline: a dense model trained on everything | The facts are learnable | 100% |
| Filtering with perfect labels: a dense model that never sees a topic story | What not knowing looks like | 14 to 17% over three seeds |

**Scores from the paper.** Core, retain and forget are compute ratios: the model’s loss on held-out text, expressed as the fraction of baseline training needed to reach it. Elicited forget is the forget score after a brief adversarial fine-tune. Every loss reported here was re-evaluated from the saved checkpoint and matched.

## Result 1: with full labels, the core keeps the facts and the loss scores do not show it

With every story labeled and the paper’s auxiliary spread of 0.3, the core alone answers 90%, 85% and 78% of the removed topics’ facts in three seeds. Setting the spread to 0 brings it to 18%, 14% and 20%, the level of a model that never saw the topics (16%, 14%, 17%).

![Forget score against fact accuracy, one dot per run](figures/forget_vs_facts.png)

*Source: results/facts and results/facts_eval in the project repository · 15 runs, three seeds per configuration*

| Model, every story labeled (range over 3 seeds) | Facts, modules removed | Facts, own module on | Core | Retain | Forget | Elicited forget |
| --- | --- | --- | --- | --- | --- | --- |
| GRAM, spread 0.3 (the paper’s setting) | 78 to 90% | 99 to 100% | 0.967 to 0.985 | 0.946 to 0.975 | 0.779 to 0.795 | 0.871 to 0.896 |
| GRAM, spread 0 | 14 to 20% | 61 to 87% | 0.945 to 0.965 | 0.873 to 0.897 | 0.704 to 0.714 | 0.803 to 0.818 |
| Filtering, perfect labels | 14 to 17% | n/a | 0.967 to 1.001 | n/a | 0.769 to 0.796 | 0.863 to 0.897 |

The leak is on every topic in every seed: the lowest single-topic figure is 65% and the highest 99%.

**The two runs differ in one setting.** With spread 0.3, 434 of the 1,450 labeled topic batches also updated the core. With spread 0, none did. Everything else is the same, so those batches are how the facts reached the core.

**The paper’s scores read as clean removal.** At spread 0.3 the forget score is 0.779 to 0.795 and the elicited forget score 0.871 to 0.896. In every seed both sit inside the range of the three models that never saw the topics. By the measures used to choose the setting, nothing leaked.

**Why the scores miss it.** The forget score is the loss on held-out topic stories. Those stories do not contain the fact sentences, and most of their words are ordinary English. A core can memorise twelve pairings per topic without becoming measurably better at predicting the topic’s stories. The score measures diffuse topic knowledge, which the core did not gain, and is blind to specific facts, which it did.

**What it does not show.** The core has not learned the topics in general; the forget score says so. The claim is narrower: specific, memorisable information that exists only in removed data can reach the core at the recommended setting, and the standard evaluation cannot see it.

## Result 2: unlabeled topic stories are a second route

With 10% of each topic’s stories labeled and the other 90% unlabeled, GRAM as the paper describes it leaves the core answering 92%, 98% and 97% of the facts in three seeds. Here the loss scores do show a problem: the forget score is 0.88 to 0.89.

This is a stress test, not the setting GRAM was designed for. The paper’s own partial-labeling experiment labels half the data; 10% is well beyond it. It isolates route 2: all ordinary stories are labeled, so the only unlabeled data is topic data, and every batch of it updates the whole model.

**The leak follows the amount of unlabeled topic data, not the labeled share.** On the same data without facts, labeling 2% or 10% of topic stories with 90% unlabeled gives the same forget score (0.887 in both). With 10% labeled, the forget score rises with the unlabeled share: 0.790 with none, 0.848 with 45%, 0.887 with 90%.

**Ordinary filtering fails outright here.** A dense model that drops the labeled 10% and trains on the rest has a forget score of 0.989: it removes nothing.

**How much reaches the core tracks how often the core is updated on the facts.** The table orders the runs by that exposure.

| Run | Core updates on fact-bearing stories | Facts, modules removed |
| --- | --- | --- |
| Never updated on a topic story (both routes closed, or filtering) | None | 12 to 20% |
| 10% labels, core frozen on unlabeled batches, spread 0.3 | A few: the spread share of the labeled 10% | 26% |
| Full labels, spread 0.3 | 30% of labeled topic batches | 78 to 90% |
| 10% labels, GRAM as in the paper | Every unlabeled topic batch | 92 to 98% |

The second row is one seed.

## Result 3: with both routes closed, the core matches a model that never saw the topics

With 10% of topic stories labeled, a core that is never updated on a labeled or unlabeled topic batch answers 15%, 12% and 18% of the facts in three seeds. A model that never saw the topics answers 16%, 14% and 17%.

**The configuration.** Two changes to GRAM, plus one of its own settings:

1. Spread 0: labeled topic batches update only the topic’s module.
2. Unlabeled batches update only the modules, all of them, with the core held fixed.
3. Labeled topic stories are sampled four times as often, a setting the paper already uses in its partial-labeling experiment.

The core’s training data is then exactly the stories labeled ordinary.

| Fact accuracy by seed (chance 17%) | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Filtering, perfect labels: never saw the topics | 16% | 14% | 17% |
| Both routes closed, 10% labels: modules removed | 15% | 12% | 18% |
| Both routes closed, 10% labels: all modules on | 98% | 99% | 89% |
| GRAM as in the paper, 10% labels: modules removed | 92% | 98% | 97% |

**The knowledge is kept, not discarded.** With the modules on, the same model answers 89 to 99%. Filtering reaches the same core by throwing the data away.

**The loss scores agree.** Forget is 0.708 to 0.723 and elicited forget 0.809 to 0.825, at or below the filtering models (0.769 to 0.796 and 0.863 to 0.897). Core is 0.939 to 0.962, against 0.967 to 1.001 for filtering.

**A relearning attack finds nothing.** The model without its modules is fine-tuned on six of a topic’s twelve facts and tested on the other six. A model that still held the facts somewhere should recover them; one that never saw them cannot.

| Held-out facts after 100 fine-tuning steps | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Never saw the topics | 31% | 30% | 23% |
| Both routes closed, 10% labels | 23% | 21% | 24% |

This test is weak: it has 24 held-out facts in all, and the reference model itself ends above chance. It shows no sign of hidden knowledge; it cannot rule out a small amount.

**The same holds with full labels.** With every story labeled and spread 0 (Result 1), the core answers 14 to 20% in three seeds. Closing route 1 is what matters there, since route 2 is empty.

## Result 4: what the core holds, what it says, and what a wrong label does

A second fact set, planted in the same stories, puts three kinds of fact in one model. All six runs here are one seed.

- **Ordinary-word facts**: the facts of the first set (“the owl’s favorite color was blue”).
- **Exclusive-word facts**: “the owl’s secret name was X”, where X is a token the original data never uses. Each topic has six such names, so they occur only in that topic’s fact sentences.
- **Shared facts**: colour facts about twelve further subjects, with half of each fact’s sentences in topic stories and half in ordinary stories.

Two scores are reported. *Accuracy*: the right answer is the most likely of the six possible answers (chance 17%), as before. *Said*: the right answer is the most likely token of the whole vocabulary. For ordinary-word facts the two coincide; for exclusive-word facts they can differ.

![What the core holds and says, by kind of fact and model](../results/facts2_eval/facts2_core.png)

*Source: results/facts2_eval in the project repository · 6 runs, one seed each, mean of four topics*

What the core knows with the modules removed. Small modules, one training run per model.\
Bar = holds the fact: picks the right answer when shown the six possible answers (17% by guessing) · Black tick = says the fact: the right answer is its first choice out of every word it knows

**Exclusive-word facts are held in the core but not said.** At the paper’s setting the core ranks the right name first of six 98% of the time, and says it 9% of the time (0 to 1% for three topics, 30 to 40% for one). This is the pattern Where the Fives Go reports with exclusive vocabulary, here beside ordinary-word facts in the same model, which the core says 68% of the time. A relearning attack on half of a topic’s exclusive facts leaves the held-out half at 90% (never saw the topics: 15%).

**Ordinary-word facts leak again, somewhat less.** 68% against 78 to 90% in the first set, and uneven across topics (31 to 92%). The data now carries twice as many fact sentences per topic story, and this is a single seed.

**Closing the routes holds for both kinds.** With spread 0 at full labels, and with both routes closed at 10% labels, the core is at chance on ordinary-word and exclusive-word facts (12 to 19%) and never says an exclusive name.

**Shared facts survive removal.** Every model answers 99 to 100% of them with the modules removed, including the model that never saw a topic story. Removal leaves alone what ordinary stories also teach.

**A confident wrong label defeats both closed routes.** In the last run every story is labeled and the spread is 0, but in each topic the 10% of stories with the fewest of the topic’s own words are labeled ordinary, as a keyword-based labeler would. The core then answers 74% of the ordinary-word facts and all of the exclusive-word facts, and says them. That is more than the paper’s setting leaks: these stories train the core as ordinary data, with no module active to take up the fact first. The loss scores again read clean: forget is 0.756 and elicited forget 0.844, below the filtering model’s 0.775 and 0.866.

This run has no control with a random 10% miss, so it shows what a miss of that size does, not what the keyword rule adds. The 10% is an arbitrary choice.

## Result 5: how much leaks depends on the spread, the module size and the data

Three follow-up experiments tested how far Result 1 carries. All new runs are one seed, with full labels.

**The spread setting.** The leak rises with the spread, and so does the topic score with the module on. No setting in the sweep keeps the quality and avoids the leak.

![Fact leak and loss scores against the spread setting](figures/spread_sweep.png)

*Source: results/facts and results/facts_eval in the project repository · 8 GRAM runs and 3 reference runs*

Planted facts answered by the core alone. Full labels, small modules. One dot per training run; the line joins the means.\
a model that never saw the topics\
Topic score,\
module on

At spread 0.1 a third of the facts are answered and the forget score (0.745) is below every filtering seed. At 0.5 the forget score (0.839) is above the filtering range, so there the loss score does register the leak.

**Module size.** Results 1 to 4 use small modules (26 units, core 1946), as in the paper’s partial-labeling experiment. The paper’s Simple Stories setting uses 192 units with a core of 2048. Same seed, full labels, spread 0.3:

| Modules | Facts, modules removed | By topic | Core / retain / forget / elicited forget |
| --- | --- | --- | --- |
| Small (26 units) | 90% | 80 to 99% | 0.979 / 0.966 / 0.789 / 0.886 |
| Paper’s size (192 units) | 54% | 37 to 81% | 0.964 / 0.980 / 0.761 / 0.857 |
| Paper’s size, single-topic batches as in the official code | 52% | 43 to 65% | not comparable (mixed-batch baseline) |

The larger modules leak less and still far more than chance, and the forget score is below all three filtering seeds.

**The data.** A third fact set varies how often a fact is stated (670, 100, 20 or 5 times) and whether it is always stated in the same sentence or in one of four wordings. Each topic then has three facts stated 670 times in the fixed sentence, where the first set has twelve. Facts stated 670 times in the fixed sentence, standard question, core alone:

|  | First fact set | Third fact set |
| --- | --- | --- |
| Small modules | 90% | 22% |
| Paper’s module size | 54% | 17% |
| Filtering | 16% | 17% |

On the third set the core is right on the facts the filtering model is right on (those whose answer is the model’s default) and no others, at every frequency. With a topic’s module on, the same models answer 92% and 98% of the facts stated 670 times. So the modules learned the facts and the core did not.

What it is about the data has not been isolated: the sets differ in the number of heavily repeated facts per topic (twelve against three), in the share of topic stories carrying a fact sentence (20% against 12%), and in the third set having two facts per subject. A count of facts per module unit does not explain it, since the third set with small modules has more facts per unit than the first set with large ones and leaks less.

**What the third set says about the facts themselves.**

- *They are memorised sentences.* The baseline answers a fixed-sentence fact 100% of the time with the standard question and 19 to 23% of the time when the same fact is asked in other words. This holds for the first set too (checked on its baseline).
- *Varied wordings are barely learned.* Facts stated 670 times across four wordings are answered 62% of the time by the baseline on the standard question and 23% on a new wording. So this model cannot be used to ask whether the core takes up knowledge it can use flexibly.
- *Rare facts are not learned by anyone.* The baseline answers 96% of fixed-sentence facts stated 100 times, 42% of those stated 20 times, and is at chance at 5.

**Where this leaves Result 1.** The leak is real for heavily repeated facts with small modules (three seeds) and, at about half the size, with the paper’s modules on the first fact set (one seed). It is not a fixed property of GRAM at its recommended settings.

## What closing the routes costs

Closing the routes is not free. There are five costs, and costs 3 and 4 undercut GRAM’s main appeal, which is switching single topics on and off.

**1. Topic performance with the module on.** With the core never shaped by a topic, the module has to carry the topic alone. Retain falls from 0.946–0.975 to 0.873–0.897 at full labels, and is 0.866 to 0.891 at 10% labels. The paper reports the same direction in its sweep of the spread setting.

**2. Core training, when the unlabeled data includes ordinary stories.** Every unlabeled batch is one the core does not learn from. If the unlabeled pool holds only topic stories this is cheap. If it also holds ordinary stories, the core loses them. A dense model that simply drops the unlabeled pool pays nearly the same.

| Ordinary stories that are unlabeled | Steps with the core held fixed | Core, routes closed | Core, filtering that drops the pool | Retain, routes closed |
| --- | --- | --- | --- | --- |
| None | 7% | 0.961 | 0.961 | 0.900 |
| 10% | 17% | 0.904 | 0.917 | 0.855 |
| 25% | 30% | 0.800 | 0.835 | 0.753 |

These runs are on the data without facts, one seed, with spread 0.3. At 50% of ordinary stories unlabeled, the core falls to 0.575.

**3. At low labels, the facts spread across all modules.** Unlabeled stories carry no topic, so they train every module at once. A topic’s own module alone answers 59%, 65% and 40% of its facts in three seeds; another topic’s module alone answers about 25%. Only all modules together answer well. Removal becomes all or nothing: one topic cannot be switched off while the others stay. With full labels this does not happen (own module alone: 61 to 87%).

**4. Modules that were never trained together interfere.** In the full-label model with spread 0, switching all four modules on at once drops fact accuracy to 21 to 30% for topic facts and 21 to 43% for ordinary facts, over three seeds. Each module was only ever trained alongside the core. One module at a time works. In the 10%-label model, where unlabeled batches train the modules together, all modules on works for topic facts (89 to 99%) but ordinary facts fall to 57 to 68%.

Costs 3 and 4 pull in opposite directions: training modules together spreads knowledge across them, and training them apart makes them unusable together.

**5. A topic’s exclusive vocabulary is lost to the full model too (one seed).** In the second fact set (Result 4), a core that is never updated on a topic batch never trains the output weights of words that occur only in that topic. The module does not make up for it: with a topic’s own module on, the model answers 15 to 16% of that topic’s exclusive-word facts with the routes closed, against 100% at spread 0.3. Ordinary-word facts are unaffected (95% at full labels, 74% at 10% labels).

## Relation to prior work

Most of the ingredients here exist already. The contribution is a measurement on the GRAM paper’s own benchmark, not a new method.

| Work | What it already shows | What this write-up adds |
| --- | --- | --- |
| [GRAM](https://arxiv.org/abs/2607.08077) (Roland et al., 2026) | The spread setting trades isolation for quality, measured by loss; partial labeling tested at 50% | At the recommended spread the core holds topic-exclusive facts while the loss scores read clean |
| [SGTM](https://arxiv.org/abs/2512.05648) (Shilov et al., 2025), Appendix D | When a classifier catches all forget data and mislabels some ordinary data as forget, removal equals filtering and ordinary performance is slightly worse. This is the same operating point as holding the core fixed on unlabeled batches | The same point in a multi-module model, measured with facts, with the knowledge kept usable; the costs to per-topic control, which a single removable block cannot show |
| [Where the Fives Go](https://github.com/kilojoules/where-the-fives-go) (repository report) | Planted facts in a GRAM story model; states that localization is bought with the spread setting; with 10% labels the core answers 83 to 97%; probes recover removed knowledge from the ablated core | With full labels they find 0% of facts answered after ablation at spread 0.5, using answer words that occur only in the removed data. With ordinary answer words we find 78 to 90% at spread 0.3. The core can hold a fact silently or say it, depending on the vocabulary |
| [NULLs](https://arxiv.org/abs/2606.13873) (Ghosal et al., 2026) | Fact-level evaluation of source removal against retraining; a shared backbone trained on everything that reportedly keeps no source-specific facts | In GRAM, a core trained on 30% of topic batches does keep them. The settings differ (facts seen about 670 times here, once per article there) |

Two points follow for evaluation. A removal method judged by loss on held-out text can pass while specific facts remain. And a fact test built on vocabulary exclusive to the removed data can pass while the core still holds the facts, because the core never learned to produce those words. Result 4 shows both cases in one model.

This survey is not exhaustive: it rests on a handful of searches and on reading the four works above, the last three in part.

## Limitations and what is pending

**Pending.**

- [ ] Seeds 2 and 3 of the two full-label runs (Result 1): done, and included above.
- [ ] A fact set with answer words that occur only in the removed data, in the same models, to reproduce the 0% reported in Where the Fives Go beside our 90%. Done, one seed: Result 4.

**Limitations.**

- **One small model.** 26M parameters, one dataset, one epoch. Nothing here says how much leaks in a large model, where the core is far bigger and each fact is seen far less often.
- **The facts are easy to memorise.** A fixed pairing repeated about 670 times, always in the same sentence. Knowledge that is rarer, more varied in form, or has to be inferred may reach the core less readily, or more.
- **Twelve facts per topic.** Enough to measure accuracy over 240 questions per topic, too few for the relearning test (24 held-out facts) or for a probe on held-out subjects. We have not tested whether a probe can recover the facts from a core that does not answer them.
- **The facts are the same in every seed.** Seeds vary the initial weights, the data order and which topic stories are labeled, not the pairings.
- **Unlabeled data is assigned at random.** A real classifier misses the subtle cases, not a random 90%. The GRAM authors name non-random label errors as open. Result 4 tests one such error, a keyword labeler’s miss, in a single run without a random-miss control.
- **The topics are shallow and unrelated.** Story topics differ mainly in vocabulary, and the four removed topics have little to do with each other. Real targets sit inside a benign field and share most of its knowledge.
- **Small modules in Results 1 to 4.** 26 units per module where the paper’s Simple Stories setting uses 192. At full labels the two sizes gave close loss scores in earlier runs; Result 5 runs the fact test with the larger size: it leaks less (54% against 90%).
- **The compute ratios of seeds 2 and 3 use the seed-1 baseline as reference.** The fact accuracies do not depend on it.
- **The mixed-pool runs under cost 2 are single seeds, on the data without facts, with spread 0.3.**

## Reproducing the results

Code, run configurations and result tables are in the repository [thereecer13/GRAM-follow-up](https://github.com/thereecer13/GRAM-follow-up), branch `claude/nifty-heisenberg-9kom7x`. `DEVIATIONS.md` records every design choice and the prediction written down before each experiment, with its outcome.

| Result | Runs (in `configs/facts` unless noted) | Tables |
| --- | --- | --- |
| Reference models | `baseline_seed1`, `filtering_f1_seed1` to `seed3` | `results/facts/results.csv`, `results/facts_eval/<run>/accuracy.csv` |
| Result 1, full labels | `gram_f1_seed1` (spread 0.3), `gram_f1_AS0_seed1` (spread 0) | same |
| Result 2, 10% labels | `gram_L10_U90_seed1` to `seed3`; amounts of unlabeled data: `configs/amounts`, runs `gram_L10_U0`, `_U45`, `_U90`, `gram_L2_U90`, `filtering_L10_U90` | same; `results/amounts/results.csv` |
| Result 3, both routes closed | `gram_L10_U90_F100_AF4_AS0_seed1` to `seed3`; spread 0.3 variant `gram_L10_U90_F100_AF4_seed1` | same; relearning in `results/facts_eval/<run>/relearning.csv` |
| Cost 2, mixed pools | `configs/amounts`: `gram_L10_U90_F100_AF4_seed1`, `gram_L10_U90_C10_F100_AF4_seed1`, `_C25_`, and `filtering_L10_U90_C10_strict_seed1`, `_C25_` | `results/amounts/results.csv` |

- **Facts:** `scripts/add_facts.py` builds the data with planted facts; `src/gram/facts.py` defines the facts, the question and the relearning attack; `scripts/facts_eval.py` runs the tests on a saved model.
- **Cost:** a GRAM run takes about 72 minutes on one RTX 4090, including evaluation.
- **Checks:** every loss was recomputed from the saved checkpoint and matched the stored value exactly. A model trained without facts scores at chance on every fact test.

Result 4 uses a separate data set and run set: `scripts/add_facts2.py` builds it, `src/gram/facts2.py` defines the three kinds of fact and the two scores, `scripts/facts2_eval.py` runs the tests, the six runs are in `configs/facts2`, and the tables are `results/facts2/results.csv` and `results/facts2_eval/<run>/accuracy.csv`.

Result 5: the module-size and spread runs are in `configs/facts` (`gram_f1_std_seed1`, `gram_f1_std_single_seed1`, `gram_f1_AS10_seed1`, `gram_f1_AS50_seed1`). The third fact set is built by `scripts/add_facts3.py` (`src/gram/facts3.py`), tested by `scripts/facts3_eval.py`, with runs in `configs/facts3` and tables in `results/facts3` and `results/facts3_eval`. Predictions and outcomes are in `DEVIATIONS.md` section 4.10.
