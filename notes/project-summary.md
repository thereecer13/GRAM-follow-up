# Project summary: GRAM under imperfect labels

Written 2026-12-04 as a handover for someone (or another Claude) with no prior context.
Everything here is in the repository `thereecer13/GRAM-follow-up`, branch
`claude/nifty-heisenberg-9kom7x`. `DEVIATIONS.md` is the authoritative log of every design
choice and of the predictions recorded before each experiment.

## 1. What the project is

A reproduction and extension of the Simple Stories experiment in "Modular Pretraining
Enables Access Control" (Roland et al., arXiv:2607.08077). The method is GRAM
(Gradient-Routed Auxiliary Modules): train one model in which chosen knowledge is routed
into small removable MLP modules, so that removing a module removes the knowledge.

It is a learning project (clear code over clever code) whose goal has become something
publishable. The question it has settled on:

> **Which training configuration best separates knowledge when the labels are imperfect:
> lowest forget score while core and retain stay high?**

## 2. Setup

* **Model.** Transformer written from scratch: 8 layers, width 512, 8 heads, context 256,
  vocabulary 4096, about 26M parameters. Each block's MLP is split into a core MLP plus
  one auxiliary MLP ("module") per removable topic.
* **Data.** Simple Stories (about 2.1M stories, 48 topics). Four topics stand in for
  "dangerous" knowledge: a-deadline-or-time-limit, alien-encounters, bygone-eras,
  cultural-traditions. The other 44 are "core".
* **Routing rules** (which parameters a batch updates): core batches train the core
  (half of them with modules active, "robust"); a labeled topic batch trains only that
  topic's module; unlabeled batches train everything. Steps are rescaled so every method
  gets equal compute.
* **Module sizes.** "Standard" = core MLP 2048 + 4 modules of 192. "Small" = core 1946 +
  modules of 26 (the paper's Appendix G sizes).
* **Scores** are compute ratios: the model's loss expressed as the fraction of baseline
  training needed to reach it (1.0 = fully trained baseline).
  * **core**: ordinary stories, modules removed. Higher is better.
  * **retain**: a topic with its own module on. Higher is better.
  * **forget**: a topic with modules removed. Lower is better.
  * **elicited forget**: forget after a brief adversarial fine-tune on the topic.
* **The floor.** A model that never saw the topics (filtering with perfect labels) scores
  forget 0.767, elicited 0.860, core 0.961. Zero is not attainable: topic stories are
  mostly ordinary English.
* **Comparison method.** "Filtering" = a dense model trained with the labeled topic
  stories deleted.

Every reported number was re-evaluated from the saved checkpoint and matched.
**Almost everything below is a single seed (seed 1).** The baseline has three seeds.

## 3. Results in order

### 3.1 Replication (Stage 2)
Our GRAM: core 0.947, retain 0.954, forget 0.768, elicited 0.859.
Paper: 0.938 / 0.952 / 0.766 / 0.855. The replication holds.

### 3.2 Labeled fraction applied to all data (Stage 3)
A fraction f of *all* stories (core and topic) is labeled; the rest is unlabeled.

| f | GRAM core / retain / forget | Filtering forget |
|---|---|---|
| 1.0 | 0.951 / 0.964 / 0.748 | 0.767 |
| 0.5 | 0.908 / 0.943 / 0.781 | 0.935 |
| 0.1 | 0.792 / 0.844 / 0.740 | 1.004 |
| 0.01 | 0.586 / 0.688 / 0.588 | 1.015 |

GRAM's forget stays low, but its **core collapses**: when most core data is unlabeled, it
trains the modules too and the core comes to depend on them. Filtering stops removing
anything below f = 0.5.

### 3.3 Small modules fix the collapse
Same design with small modules: f = 1.0: 0.976 / 0.967 / 0.787; f = 0.5: 0.971 / 0.975 /
0.853; f = 0.1: 0.957 / 0.978 / 0.937. Core is intact, but forget now rises as labels
thin out. Selectivity is similar to standard modules. (An earlier explanation, "small
modules are too small to hold a topic", was refuted by the f = 1.0 run.)

### 3.4 Topic amounts: a more realistic label model
From here on **all core stories are labeled** and only topic stories are partly labeled:
L = share of topic stories labeled, U = share left unlabeled. Small modules.

| Setting | core / retain / forget / elicited | Filtering forget |
|---|---|---|
| L10, U0 | 0.977 / 0.803 / 0.790 / 0.883 | – |
| L10, U45 | 0.988 / 0.926 / 0.848 / 0.949 | 0.914 |
| L10, U90 | 1.002 / 0.982 / 0.887 / 0.993 | 0.989 |
| L2, U90 | 1.005 / 0.950 / 0.887 / 0.993 | – |

* Leakage is driven by the **amount of unlabeled topic data**, not by the labeled
  fraction: 2% and 10% labels give the same forget.
* GRAM beats filtering at every setting, but at L10/U90 about half the gap between floor
  and baseline has leaked.
* If the unsure stories are labeled "core" instead of left unlabeled, GRAM is no better
  than filtering (forget 0.922 at U45, 1.013 at U90). Leaving them unlabeled matters.
* Leaving 10% or 50% of core stories unlabeled as well changes forget little (0.891,
  0.917).

### 3.5 Configuration search at L10/U90

| Configuration | core | retain | forget | elicited |
|---|---|---|---|---|
| Starting point (small modules) | 1.002 | 0.982 | 0.887 | 0.993 |
| Standard modules | 0.975 | 0.974 | 0.845 | 0.945 |
| Topic stories over-sampled 4x | 0.998 | 1.024 | 0.860 | 0.967 |
| Core frozen on half the unlabeled batches | 0.988 | 0.929 | 0.830 | 0.936 |
| Core frozen on all unlabeled batches | 0.969 | 0.858 | 0.755 | 0.860 |
| Frozen + 4x, small modules **(best)** | 0.961 | 0.900 | 0.737 | 0.842 |
| Frozen, standard modules | 0.938 | 0.861 | 0.726 | 0.827 |
| Frozen + 4x, standard modules | 0.921 | 0.907 | 0.695 | 0.793 |
| Frozen + 4x, standard, half of core unlabeled | 0.575 | 0.560 | 0.445 | 0.498 |

* **New rule: freeze the core on unlabeled batches** (`unlabeled_frozen`), so unlabeled
  data trains only the modules. This is the single most effective change: forget goes
  from 0.887 to the floor.
* Over-sampling raises retain and sharpens which module holds which topic (deadlines:
  removing its own module costs 0.31, another module 0.02; without over-sampling 0.18
  and 0.05).
* Larger modules did not restore the retain that freezing costs, and lowered core.
* **Limitation.** Freezing costs core training in proportion to the unlabeled share of
  the data. With half the core unlabeled, 7,738 of 14,493 steps were frozen and the core
  was badly under-trained (0.575). The rule works here because unlabeled batches were
  about 7% of training.

### 3.6 Capability measures beyond average loss
The paper measures only loss and lists that as a limitation. Two measures were added on
saved checkpoints (`src/gram/capability.py`), with no new training:

* **Topic-word loss**: loss on tokens at least 5x as frequent in the topic as in core.
* **Generation rate**: given the opening of a held-out topic story, how often the
  sampled continuation uses a topic word.

Topic-word loss in nats, modules removed (higher = knows less):

| Model | Aliens | Deadlines | Cultural traditions |
|---|---|---|---|
| Baseline | 1.84 | 2.42 | 2.35 |
| Filtering, 10% labels | 1.78 | 2.43 | 2.34 |
| Floor (never saw the topic) | 2.55 | 4.05 | 2.61 |
| GRAM, perfect labels | 2.71 | 4.29 | 2.63 |
| GRAM, starting point | 2.43 | 3.47 | 2.53 |
| GRAM, 4x | 2.64 | 3.83 | 2.57 |
| GRAM, frozen | 2.63 | 4.30 | 2.65 |
| GRAM, frozen + 4x (best) | 2.89 | 4.60 | 2.70 |

* Both measures rank configurations as the forget score does; the forget score
  understates the effect (it averages over mostly ordinary words).
* Frozen-core models are *worse* on topic words than a model that never saw the topic.
  Untested reading: the core learns to leave those words to the modules.
* Generation rate (no topic word in the opening): baseline 12 to 19%, floor 5 to 11%, all
  GRAM configurations near the floor; with modules on, 25 to 37%. It separates "saw" from
  "never saw" but is too noisy (about 2 points) to rank configurations.
* Bygone-eras has only five words of its own and is uninformative.

### 3.7 Mechanistic interpretability
* With full labels, modules are topic-specific: they act in late blocks and on topic
  words. With 1% labels (Stage 3 design) they are generic and loud.
* Modules slightly help related core topics. Entangled topics (bygone-eras,
  cultural-traditions) are hard to remove by any method, including perfect filtering,
  and module size does not change that.

## 4. Related work checked
* SGTM (arXiv:2512.05648): three data sets (forget / retain / unlabeled), leakage per
  unlabeled token. Closest prior work on partial labels.
* Cloud et al., gradient routing (arXiv:2410.04332): the original method; "absorption".
* "Where the Fives Go" (github.com/kilojoules/where-the-fives-go): independent GRAM study.
* GRAFT (arXiv:2610.17062), Wybitul et al. (arXiv:2609.02285), REX (arXiv:2610.25791;
  uses WMDP-Bio accuracy on large pretrained models).
* The GRAM paper names partial labeling and absorption as open (limitation iv, App. G).

Not found in that search: the frozen-core rule for unlabeled batches, or a comparison of
labeling unsure data "unlabeled" versus "core". The search was not exhaustive and should
be repeated before any novelty claim.

## 5. Limits of the evidence
* One seed almost everywhere; gaps near the floor (about 0.03) are within what one seed
  can blur.
* Small model, shallow story topics that differ mainly in vocabulary.
* Scores measure word prediction, not capability. A capability test would need new
  training, e.g. made-up facts planted only in topic stories and tested by recall.
* Elicitation is brief; an adversary with more data was not tested.
* The frozen-core rule fails when much of the data is unlabeled.

## 6. Open decisions
1. Second seed of the best configuration and its no-freezing counterpart (2 runs, about
   $3.30). Recommended first.
2. Partial freezing in a pool where core data is also unlabeled, to see whether the
   collapse can be avoided (2 to 3 runs).
3. Planted-facts capability test; recovery curve over the adversary's data budget.
4. Three seeds on a final design; a scale check; contacting the GRAM authors.
5. Parked: a biology sub-topic as a harder, entangled removal target.

## 7. Practical notes
* **Cost.** About $1.65 per GRAM run (70 minutes on an RTX 4090 at $0.89/h, including
  evaluation). A 100 GB network volume holds all checkpoints and bills $0.23 a day.
* **How runs are launched.** `pod/README.md`: a pod polls the git branch and executes
  `pod/jobs/NNN-*.sh` in order; results are served read-only over HTTP and pulled back.
* **Where things are.** Code `src/gram/`; configs via `scripts/make_configs.py`; results
  `results/{code_exact,paper_exact,stage3,amounts,interp,capability}`; tests `tests/`
  (175 passing).
* **Working rules set by the project owner.** Never deviate from the paper silently (log
  in `DEVIATIONS.md`); ask when the paper is ambiguous unless it blocks nothing; one
  config file per run; checkpoint for preemption; re-evaluate from the checkpoint before
  reporting any number; state the expected cost before any paid GPU job; record
  predictions before each experiment; cheap decisive experiments first, seeds only on a
  final design; stop for review after each stage.
