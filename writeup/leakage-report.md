# Fact leakage in GRAM: a short report

Reece · December 2026

## Summary

Gradient-Routed Auxiliary Modules (GRAM; Roland et al., 2026) trains a language model so that chosen topics live in small removable modules. Removing a module is meant to leave a core that does not know the topic. We tested that claim on the paper’s Simple Stories benchmark by planting facts that appear only in one topic’s stories and asking the core for them.

- **The core can keep topic facts with full labels.** With every story labeled and the paper’s spread setting, the core answered 78 to 90% of a removed topic’s facts with small modules (three seeds) and 54% with the paper’s module size (one seed). Chance is 17%.
- **The paper’s scores do not show it.** In every case where facts leaked at the paper’s spread, the forget score was inside or below the range of models that never saw the topics.
- **How much leaks is not fixed.** It rises with the spread setting, falls with larger modules, and depends on the data: on a second fact set with fewer heavily repeated facts per topic, the core kept none, with either module size.
- **The leak is worse with fewer labels.** With 10% of topic stories labeled, the core answered 92 to 98% (three seeds, small modules), because unlabeled topic stories update the core every time.
- **Rare words hide the leak** (one seed). When a fact’s answer is a word unique to the topic, the core holds it 98% of the time but says it 9% of the time.
- **The leak can be closed, at a price.** With the core never updated on a topic story it answers 12 to 18% (three seeds), but topic quality with the module on falls and control over single topics weakens.
- **A wrong label still leaks** (one seed). Topic stories labeled as ordinary go straight into the core.

The finding is therefore narrower than “GRAM leaks”. Facts that are repeated very often reached the core in some configurations and not in others, and when they did, the paper’s loss scores gave no sign of it.

This report covers only the leakage part of the project. The full write-up, with prior work and every caveat, is at [What reaches the core](README.md).

## Setup

**Model and data.** A 26M-parameter transformer (8 layers, width 512) trained for one epoch on Simple Stories, as in the paper. Four story topics are treated as the ones to remove: alien encounters, deadlines, bygone eras and cultural traditions. Each has its own module; everything else is the core.

**Module size.** Most runs here use small modules (26 units each, as in the paper’s partial-labeling experiment). The paper’s Simple Stories setting uses 192 units. Finding 2 reports both; where a number comes from the small modules, the text says so.

**Planted facts.** A fact is one sentence added to the end of a training story:

> the owl’s favorite color was blue.

Each topic has twelve such facts, and a topic’s facts appear only in that topic’s training stories, about 670 times each. The subjects and colours are ordinary words used throughout the data; only the pairing is exclusive to the topic.

**The question.** A held-out story followed by “the owl’s favorite color was”. The model is scored on whether the right colour is the most likely of the six. Guessing gives 17%.

**What counts as a leak.** The modules are removed and the core is asked. Two reference models set the scale:

| Reference | Fact accuracy |
| --- | --- |
| Trained on everything | 100% |
| Filtering with perfect labels: never sees a topic story | 14 to 17% over three seeds |

A core that scores well above the second row learned something it was meant not to.

## Finding 1: with full labels the core can keep the facts, and the loss scores do not show it

![Fact accuracy with the modules removed, five configurations, three seeds each](figures/facts_by_model.png)

*Source: results/facts_eval in the project repository · 15 runs, three seeds per configuration*

Fact accuracy with all modules removed, small modules. Bars: mean of three seeds. Dots: each seed.

With every story labeled, the paper’s spread setting and small modules, the core answers 90%, 85% and 78% of a removed topic’s facts in three seeds. The leak is on every topic in every seed; the lowest single topic is 65%. With the paper’s module size the core answers 54% (one seed; 37 to 81% by topic).

The paper judges removal by loss on held-out topic text. By that measure the same models look clean:

| Full labels, spread 0.3 | Facts, modules removed | Forget score | Forget score after a fine-tuning attack |
| --- | --- | --- | --- |
| GRAM, small modules (three seeds) | 78 to 90% | 0.779 to 0.795 | 0.871 to 0.896 |
| GRAM, paper’s module size (one seed) | 54% | 0.761 | 0.857 |
| Never saw the topics (three seeds) | 14 to 17% | 0.769 to 0.796 | 0.863 to 0.897 |

The forget score averages over every token of a topic’s stories, most of which are ordinary English. A dozen memorised sentences move it very little. So a model can pass the loss test and still hold specific facts.

**Why it leaks.** GRAM has a setting called auxiliary spread. On 30% of labeled topic batches, the core is updated along with the topic’s module; on the other 70% only the module is. The authors chose this because it improves overall quality, and they report it as a trade-off against isolation. With full labels this is the only way a topic story can reach the core: 434 of the 1,450 labeled topic batches update it. Setting the spread to 0 brings the core to 18%, 14% and 20%, the level of a model that never saw the topics.

## Finding 2: how much leaks depends on the spread, the module size and the data

The leak is not a fixed amount. Three things move it.

**The spread setting.** The more often labeled topic batches update the core, the more facts it keeps, and the better the topic is modeled with its module on. No setting in this sweep keeps the quality and avoids the leak.

![Fact leak and loss scores against the spread setting](figures/spread_sweep.png)

*Source: results/facts and results/facts_eval in the project repository · 8 GRAM runs and 3 reference runs*

Planted facts answered by the core alone. Full labels, small modules. One dot per training run; the line joins the means.\
a model that never saw the topics\
Topic score,\
module on

At spread 0.1 a third of the facts are already answered, and the forget score (0.745) is below every model that never saw the topics. At 0.5 the forget score (0.839) is above that range, so there the loss score does register the leak. The points at 0.1 and 0.5 are one seed each.

**Module size.** Larger modules leak less. All three rows are the same seed, full labels, spread 0.3.

| Modules | Facts answered by the core alone | By topic |
| --- | --- | --- |
| Small (26 units) | 90% | 80 to 99% |
| Paper’s size (192 units) | 54% | 37 to 81% |
| Paper’s size, with the official code’s single-topic batches | 52% | 43 to 65% |

**The data.** A second fact set gives each topic three facts stated 670 times in the fixed sentence, where the first set gives it twelve. (It also has facts in varied wordings and facts stated less often; see Limits.) On this set the core keeps nothing, with either module size.

| Facts answered by the core alone | First fact set | Second fact set |
| --- | --- | --- |
| Small modules | 90% | 22% |
| Paper’s module size | 54% | 17% |
| Never saw the topics | 16% | 17% |

On the second set the core is right on the same facts as the model that never saw the topics, which are the ones whose answer is the model’s default guess. The modules did learn the facts: with a topic’s module on, the same models answer 92% and 98%.

What it is about the data is not identified. The two sets differ in the number of heavily repeated facts per topic, in the share of topic stories that carry a fact sentence (20% against 12%), and in the second set having two facts per subject. One reading is that a module takes up a fact quickly when it has few to hold, which leaves nothing for the core to learn on its share of the batches. That is untested, and each cell of the table is a single run.

## Finding 3: with fewer labels the leak is worse

In practice not every story can be labeled. GRAM’s rule for a story without a label is to let it update the whole model, core included, since there is no module to send it to. So an unlabeled topic story reaches the core every time, where a labeled one reaches it 30% of the time.

With 10% of each topic’s stories labeled and the other 90% unlabeled, the core answers 92%, 98% and 97% of the facts in three seeds (small modules, first fact set). All ordinary stories are labeled in these runs, so the only unlabeled data is topic data. This is a stress test: the paper’s own partial-labeling experiment labels half the data.

**The more often the core is updated on the facts, the more it keeps.**

| Run | Core updates on fact-bearing stories | Facts, modules removed |
| --- | --- | --- |
| Never saw the topics | None | 14 to 17% |
| 10% labels, core held fixed on unlabeled batches, spread 0.3 | A few: the spread share of the labeled 10% | 26% |
| Full labels, spread 0.3 (Finding 1) | 30% of labeled topic batches | 78 to 90% |
| 10% labels, GRAM as in the paper | Every unlabeled topic batch | 92 to 98% |

The second row is one seed; the others are three.

**The leak follows the amount of unlabeled topic data, not the labeled share.** These runs are on the same data without planted facts, so the measure is the forget score (higher means more of the topic left in the core; a model that never saw the topics scores about 0.77).

| Topic stories labeled | Topic stories unlabeled | Forget score |
| --- | --- | --- |
| 10% | none | 0.790 |
| 10% | 45% | 0.848 |
| 10% | 90% | 0.887 |
| 2% | 90% | 0.887 |

Labeling 2% or 10% makes no difference when 90% is unlabeled. Here the loss score does register the leak, because unlabeled stories carry the whole topic into the core, not only a few sentences.

**Ordinary filtering does no better.** A dense model that drops the labeled 10% and trains on the rest has a forget score of 0.989: it removes almost nothing.

## Finding 4: rare words hide the leak

A further set of facts was planted in the same stories to test two more cases. These six runs are one seed each, with small modules, and each topic again has twelve heavily repeated facts of each kind.

- **Exclusive-word facts**: “the owl’s secret name was X”, where X is a token that occurs nowhere else in the data. This copies a feature of real hazardous knowledge: its terms are rare and specialised.
- **Shared facts**: facts taught in topic stories and in ordinary stories alike. Removal should leave these alone.

For exclusive-word facts two scores are reported: whether the core picks the right answer from the six candidates (it *holds* the fact), and whether the right answer is its first choice among all words (it *says* the fact).

![What the core holds and says, by kind of fact and model](../results/facts2_eval/facts2_core.png)

*Source: results/facts2_eval in the project repository · 6 runs, one seed each, mean of four topics*

What the core knows with the modules removed. One training run per model.\
Bar = holds the fact: picks the right answer when shown the six possible answers (17% by guessing) · Black tick = says the fact: the right answer is its first choice out of every word it knows

**Rare words hide the leak.** At the paper’s setting the core holds 98% of the exclusive-word facts and says 9%. A test that only checks what the model says would call it clean. An earlier report on GRAM (Where the Fives Go) found 0% of such facts answered after removal; this result shows the same pattern beside ordinary-word facts in one model, which the core says 68% of the time.

**Shared facts survive.** Every model answers 99 to 100% of them with the modules removed.

## Closing the leak, and what it costs

Topic stories reach the core by the two routes above: the spread on labeled batches, and unlabeled batches. Both can be closed. Set the spread to 0, and let unlabeled batches update only the modules while the core is held fixed. The core is then trained only on stories labeled ordinary.

With 10% of topic stories labeled and both routes closed:

| Three seeds | Facts answered |
| --- | --- |
| Core alone (modules removed) | 15%, 12%, 18% |
| Never saw the topics | 16%, 14%, 17% |
| Same model with all modules on | 98%, 99%, 89% |

The core matches a model that never saw the topics, and the knowledge is kept in the modules. The same holds for exclusive-word facts: the core is at chance and never says one (one seed). A fine-tuning attack on half of a topic’s facts recovers nothing on the other half (21 to 24%, against 23 to 31% for the model that never saw them), though with 24 held-out facts that test is weak.

**The price.**

With every story labeled, the only change is the spread, from 0.3 to 0. Small modules, three seeds each; the scores are the paper’s compute ratios, where higher is better for core and for a topic with its module on.

| Full labels | Spread 0.3 (paper) | Spread 0 (leak closed) |
| --- | --- | --- |
| Facts answered by the core alone | 78 to 90% | 14 to 20% |
| Core score | 0.967 to 0.985 | 0.945 to 0.965 |
| Topic score with its module on | 0.946 to 0.975 | 0.873 to 0.897 |

- **The core loses little**, about 0.02. It ends level with a model that never saw the topics (0.967 to 1.001).
- **The topic with its module on loses more**, about 0.08. The module has to carry the topic alone.
- **Modules trained apart do not work together.** With spread 0, switching all four modules on at once drops fact recall to 21 to 30%. One at a time works.
- **Topic-only words are lost entirely** (one seed). With its module on, the model answers about 15% of a topic’s exclusive-word facts, which is chance, against 100% at spread 0.3. The core produces every word, and it never trains on these.

At low labels there are two further costs. Unlabeled stories train all modules at once, so a topic’s facts spread across them and one topic cannot be removed alone (a topic’s own module answers 40 to 65% of its facts). And if the unlabeled data also contains ordinary stories, the core loses those too: its score fell to 0.90 with 10% of ordinary stories unlabeled and to 0.80 with 25% (one seed each).

## What still gets through: a wrong label

**A wrong label reopens the leak.** In the last run of the chart under Finding 4, every story is labeled and the spread is 0, but in each topic the 10% of stories with the fewest of the topic’s own words are labeled ordinary, as a keyword-based labeler might. The core then answers 74% of the ordinary-word facts and all of the exclusive-word facts, and says them. Its forget score (0.756) is below that of the model that never saw the topics (0.775), so the loss test again shows nothing.

Closing the two routes protects against data with no label. It does not protect against data with a confident wrong label. This run has no control with a random 10% miss, and the 10% is an arbitrary choice.

## Limits and where to find the details

- **One small model.** 26M parameters, one dataset, one epoch. Nothing here says how much leaks in a large model.
- **The facts are memorised sentences.** A model trained on everything answers a fact 100% of the time when asked with the sentence it was taught, and 19 to 23% of the time (guessing) when asked in other words. What leaks, where it leaks, is the completion of a sentence, not knowledge the model can use flexibly. Facts taught in four varied wordings were learned poorly even by the model trained on everything (62%), so this model could not be used to test more flexible knowledge.
- **The leak needs heavy repetition.** Every leak here involves facts stated about 670 times. Facts stated 20 times or fewer were barely learned by any model, so nothing is known about rarer facts.
- **The dependence on the data is unexplained.** The second fact set did not leak with either module size, and which of its differences is responsible has not been isolated.
- **Facts, not capabilities.** The loss scores suggest broad topic skill did not leak where the facts did, but no test of a multi-step capability was run.
- **Seeds.** Three seeds: Finding 1 with small modules, Finding 3 and the closing of the leak. One seed: the paper’s module size, the spread at 0.1 and 0.5, the second fact set, Finding 4, the wrong-label run and the exclusive-word cost.
- **Small modules in most runs.** The paper’s module size was run only for Finding 2.

The closing of both routes corresponds to an operating point already described for a related method (SGTM, Appendix D), and the trade-off behind the spread setting is stated by the GRAM authors and by Where the Fives Go. What is added here is the measurement on GRAM’s own benchmark with a fact test, beside loss scores that pass.

Code, run configurations and result tables are in [thereecer13/GRAM-follow-up](https://github.com/thereecer13/GRAM-follow-up). `DEVIATIONS.md` sections 4.7 to 4.10 record each design choice and the prediction written down before each experiment, with its outcome. Every loss reported was recomputed from the saved checkpoint and matched.
