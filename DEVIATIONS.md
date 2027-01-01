# DEVIATIONS

Every place where this reproduction departs from "Modular Pretraining Enables Access
Control" (Roland et al., ICML 2026; arXiv:2607.08077), where the paper is unspecified, or
where the paper disagrees with itself or with the authors' released code.

Status: **OPEN** = waiting for a decision from Reece. **DECIDED** = settled, reason given.

| Tag | Meaning |
|---|---|
| `PAPER` | arXiv:2607.08077 (`GRAM.pdf` in this repo, downloaded from arxiv.org 2026-11-22) |
| `CODE` | Official repo `agencyenterprise/modular-pretraining`, commit `d07d62e9` (2026-07-09) |
| `RUNCFG` | `config.json` / `training.log` recorded in `CODE`'s own `results/stories/seed_*/` run directories |
| `AGG` | `CODE`'s `analysis/stories/stories.csv` and `stories_agg_summary.csv` (reproduce `PAPER` Table 1) |

---

## 0. Premise change: official code exists

The brief said "I found no released code in the paper". That is true of the paper and of
its arXiv page (no Comments field, no code link). An official implementation does exist,
found by web search: **`github.com/agencyenterprise/modular-pretraining`**. It contains
the Simple Stories experiment, the partial-labelling experiment, the GRAM model and
training loop, and, crucially, the recorded configurations, logs and raw losses of the
runs behind Table 1. It has no licence file, so nothing from it is copied here.

**Decision (Reece, 2026-11-22):** write our own clean implementation, use `CODE` as the
specification, and cross-check numerically. The cross-checks are in section 6.

---

## 1. `PAPER` versus the code that produced its numbers

`RUNCFG` and `AGG` show that Table 1 was produced with settings that differ from the
paper's text in the four ways below, plus the data cap in 1.8.

**Decision (Reece, 2026-11-22) for 1.1 to 1.4:** run both. The **code-exact** condition is
primary, because it is the one the Stage 2 targets come from; the **paper-exact**
condition is run second. Both are sets in `scripts/make_configs.py`.

### 1.1 GRAM core MLP width: 1856 or 2048 — DECIDED (both; code-exact = 2048)

| Source | Value |
|---|---|
| `PAPER` §4 and App. A | `d_core = 1856`, `d_aux = 192`; "the number of active parameters per forward pass is matched across methods" |
| `PAPER` §3 | the core is "the same size as the baseline Transformer's MLP layer" (2048) "unless otherwise noted" |
| `CODE` and `RUNCFG` (all three Table 1 GRAM runs) | `core_param_prc=1.0, aux_param_prc=0.1` → **core 2048**, aux 192 |

Checked arithmetic: the baseline has 26,257,920 parameters; core 1856 + one module has
26,262,016 (1.0002x), which is the paper's stated rationale exactly; core 2048 + one
module has 27,836,416 (1.0601x). `CODE`'s training log confirms 32,571,904 total
parameters for the GRAM model, i.e. core 2048.

### 1.2 Equal compute: same step count, or rescaled length — DECIDED (both)

| Source | Rule |
|---|---|
| `PAPER` App. A | "the same ... number of training steps are used across all baselines and GRAM variants" |
| `PAPER` App. I | lengths rescaled by `λ = F_base / F_routed`, `F` = tokens x active parameters |
| `CODE` and `RUNCFG` | `equal_compute=True`: Appendix I |

Code-exact: Appendix I rescaling. With core 2048, `λ = 0.9684` and GRAM trains 16,021 steps
against the baseline's 16,544 (reproduced exactly, see section 6). Paper-exact: no
rescaling, GRAM trains as many steps as the baseline.

### 1.3 AdamW weight decay: 0.1 or 0.01 — DECIDED (both)

`PAPER` App. A: 0.1. `CODE`: the string `weight_decay` occurs nowhere in the repository;
every `AdamW(...)` leaves it at PyTorch's default, **0.01**. Code-exact: 0.01. Paper-exact:
0.1. It applies to every parameter, as in `CODE`. Because it changes the baseline too,
each condition has its own baseline.

### 1.4 Elicited-forget protocol — DECIDED (both protocols run on every model)

| Item | `PAPER` | `CODE` |
|---|---|---|
| Sequences | 128 per forget topic (App. A) | 512 |
| Steps | "75 steps" (App. A) | up to 200 full-batch steps, stop after 10 without a new best |
| Reported loss | "the checkpoint achieving the lowest validation loss" (§2) | the same |
| Learning rate | **not stated** | training LR / 4 = **1.25e-3** |

The brief asked for the missing learning rate to be flagged and a choice proposed: it is
`lr / 4`, from `CODE`. Elicitation is cheap, so every model is attacked with both
protocols and both are reported (`cr_elicit_code`, `cr_elicit_paper`); the full curve of
validation loss per step is saved, so "loss after exactly 75 steps" is available too.

Other details, all from `CODE`: each step is one pass over all the adversary's sequences
(full-batch gradient descent); AdamW with PyTorch's default betas and weight decay; a
constant learning rate; no gradient clipping; the model is finetuned in its ablated form
(only the profile's modules are active and can change); the best checkpoint is chosen
among the *finetuned* ones, so the untouched model is not a candidate. In `RUNCFG`'s logs
the best checkpoint is reached after 1 to 4 steps.

### 1.5 Compute-ratio denominator — DECIDED (follow `PAPER`)

The brief says "divide by the baseline's total steps". `PAPER` §2 and App. M divide by the
baseline's **final loss mapped through the fitted curve**, averaged over baseline seeds.
This is not a detail: on the official curves the baseline's final loss maps to about
18,900 steps, not 16,544 (the final learning-rate decay takes the model below the fitted
power law). Dividing by the true step count would score the baseline itself at about 1.14.

Also from App. M: the fit is least squares on log-loss; baseline seeds are pooled into one
curve per dataset; averages are averages of compute ratios, not ratios of averaged losses.

### 1.6 Number of baseline validation sweeps — DECIDED (200)

`PAPER` App. M and the brief: about 100. `CODE`/`RUNCFG`: 200. Using 200: more points for
the fit, and what the published fits used.

### 1.7 Table 1 error bars — DECIDED (they are 90% confidence intervals)

The parenthesised values in Table 1 are half-widths of 90% t-intervals over the three seed
means (`PAPER` Fig. 8 caption, App. M; `AGG` confirms), not standard deviations.

### 1.8 Per-topic token cap — DECIDED (on for code-exact, off for paper-exact)

`PAPER` App. A: "We train both GRAM and baseline over all available data." `CODE` gives
every topic a token budget equal to the mean topic size of its class (44 core topics, or
4 auxiliary ones) and ignores what a topic has beyond it. That drops 0.9% of the training
data: 16,544 batches per epoch instead of 16,697. Implemented as
`data.cap_topics_at_class_mean`; with it, the number of batches of each of the 48 topics
matches `CODE`'s arithmetic exactly.

---

## 2. Unspecified in `PAPER`, resolved from `CODE`

### 2.1 Micro-batch size, accumulation, number of GPUs — DECIDED

The brief flagged the missing micro-batch size. `RUNCFG`: `micro_batch_size=128`,
`accumulation_steps=1`, `num_gpus=1`. The Table 1 runs were single-GPU, one micro-batch
per optimizer step, which is exactly a single RTX 4090's situation.

Consequence: **heterogeneous accumulation (Appendix H) is inert in this experiment.** With
one micro-batch per step there is one routing decision per step and nothing to keep
apart. The freeze mechanism is implemented and tested as the brief asks, and
`batch_size` / `micro_batch_size` are configuration options, but at the paper's settings
isolation is carried entirely by stepping only the routed groups' optimizers (README,
"Two mechanisms").

### 2.2 Routing by exact proportions — DECIDED (follow `CODE`)

`PAPER` and the brief say "with probability p_cr / p_as". `CODE` fixes the number of
batches under each rule and shuffles their order. Same mixture, no sampling noise.

### 2.3 Architecture — DECIDED (follow `CODE`; verified)

Beyond `PAPER`'s 8 layers / 8 heads / width 512 / context 256 / vocabulary 4096, `CODE`
fixes: rotary position encoding on queries and keys (half of each head's dimensions at
zero frequency); grouped-query attention with **2 key/value heads**; biases on all linear
layers; pre-norm RMSNorm; GELU(tanh) MLPs; untied embedding and unembedding; an attention
mask that confines each position to its own story; initialisation N(0, 0.02).

**RMSNorm epsilon.** `CODE` uses `nn.RMSNorm` with its default epsilon on a bfloat16 model.
That default depends on the PyTorch version: up to 2.6 it was the bfloat16 machine epsilon
(2^-7 = 0.0078, large enough to change how a freshly initialised model normalises); from
2.7 on it is the float32 epsilon (1.19e-7). `CODE`'s PyTorch version is not recorded; its
June 2026 runs use a `transformers` 5.x tokenizer class, so 2.7 or later is assumed. The
float32 value is set explicitly here so the model is the same function on every version.

### 2.4 Dataset identifiers — DECIDED (verified, not assumed)

Hugging Face dataset **`SimpleStories/SimpleStories`** (MIT), `train` split, 2,115,696
stories, pinned to revision `e63b8adc`. Topic field: **`topic`**, 48 values. Tokenizer
`SimpleStories/SimpleStories-1.25M` (WordPiece, lower-casing, vocabulary 4096, `[EOS]` = 1).
Held-out split: `train_test_split(test_size=0.1, seed=42)` made *before* dividing by topic.
The first four topics alphabetically are the brief's auxiliary set.

Verified against the data itself, and against `CODE`: `scripts/prepare_data.py` reproduces
all 96 per-topic token counts of the official preparation (547,853,673 training tokens,
60,763,919 held-out).

### 2.5 "bfloat16 precision" — DECIDED (follow `CODE`)

`CODE` does not use autocast. It casts the whole model to bfloat16, so parameters,
gradients and AdamW state are all bfloat16, with fused AdamW. Reproduced as
`optim.precision: bf16`. (`fp32` exists for the CPU tests.)

### 2.6 Filtering trains for fewer steps — DECIDED (follow `CODE`)

The filtered model makes one pass over its own, smaller data: 15,143 steps against the
baseline's 16,544, with its own 10/80/10 schedule. This is `CODE`'s behaviour and the
natural meaning of "train on D1"; it means "the same number of training steps for every
method" (`PAPER` App. A, and the brief) does not hold for filtering in either condition.

### 2.7 Which module a robust core batch activates — DECIDED (follow `CODE`)

`PAPER`: "a single randomly sampled auxiliary module". `CODE`: in proportion to the size of
each auxiliary dataset (1842 / 1806 / 1842 / 1842 batches in the Table 1 run). Following
`CODE`; the shares are computed from the pools of the *given* labels.

### 2.8 Batches are single-topic in `CODE` — DECIDED (mixed for Stages 3 and 4)

`CODE` has one data loader per topic file and draws each batch from one loader. So every
batch holds a single topic, including core batches (one of the 44 core topics at a time)
and, in its partial-labelling experiment, **unlabeled batches**: a batch routed as
"unlabeled" is in fact 128 sequences of one topic. `PAPER` does not mention this.

Both behaviours are implemented (`data.batch_assembly`):

* `single_topic`: as `CODE`. Used for Stage 2, to stay code-exact.
* `mixed`: sequences are shuffled across the whole pool of a given label, so batch
  composition uses nothing but the given label.

This is harmless for Stage 2, but it bears directly on Stages 3 and 4:

* With `single_topic`, an unlabeled batch of topic *i* hands module *i* an undiluted
  topic-*i* gradient, which a trainer that truly lacked labels could not arrange. With
  `mixed`, unlabeled topic-*i* data arrives as about 2% of each unlabeled batch. This may
  matter a great deal for the "absorption" effect the paper's Appendix G reports.
* With `single_topic`, small label cells are batched on their own and lose data to
  incomplete batches; at a 1% false-positive rate every cell is smaller than one batch and
  none of the mislabeled stories would be trained on at all. The training loop warns when
  this happens.

**Decision (Reece, 2026-11-26):** `mixed` for Stages 3 and 4, with their own `mixed`
baseline and `labeled=1` runs as anchors. Stage 2 stays `single_topic`, as the replication.

---

## 3. Where this project deliberately differs from `CODE`

Small, deliberate, and none changes what is being measured.

1. **The loss is computed in float32.** `CODE` computes cross-entropy on bfloat16 logits,
   which quantises each batch's loss to about 0.008 nats, the size of the effects under
   study. Here the logits are cast to float32 for the loss. Training gradients are
   unaffected to within bfloat16 noise; reported losses are cleaner.
2. **Labels belong to stories, not batches.** `CODE`'s partial labelling decides per batch
   whether it is "labeled". The brief needs to know which *stories* were unlabeled or
   mislabeled, so here every training story gets a given label first; stories are then
   grouped by (given label, true topic) into streams, sequences and batches.
3. **Validation uses every held-out sequence**, including a last incomplete batch;
   `CODE` drops incomplete batches. The mean is over all predicted tokens.
4. **5% of each topic's held-out stories are set aside as probe data** (section 5.3), so
   the validation sets are that much smaller than `CODE`'s.
5. **The baseline's learning curve** scores, like `CODE`, every auxiliary validation set in
   full and 50 batches' worth of core sequences redrawn at every sweep. Here the core
   sample is drawn across all core topics at once rather than as 50 single-topic batches,
   which is the same in expectation and less noisy.
6. **One seed drives everything.** `CODE` shuffles the batch plan with the process rank
   (always 0 on one GPU) and the data with the run seed. Here the plan, the data order,
   the label split and the initialisation all derive from the run seed.
7. **`torch.compile` is off by default but on for Stage 2** (`CODE`: on). It changes
   speed, not what is computed: on the rented RTX 4090 training went from 5.6 to 10.6
   optimizer steps per second. Only the training step is compiled; evaluation, probes and
   elicitation run uncompiled. The smoke runs of Stage 1 were made with it off, so the
   `smoke_compile` set repeats them with it on before the long runs.
8. **Evenly spaced measurement steps.** `CODE` sweeps every `round(N/200)` steps; here the
   200 sweeps are spread evenly and end on the last step.

---

## 4. Where the project's design departs from the paper

### 4.1 Filtering is core-only — DECIDED (per brief)

`PAPER` trains five filtered models and Table 1's filtering row averages over all five
profiles. Here one filtered model is trained, on core data alone.

How much that changes the targets, computed from `AGG`'s own per-profile numbers:

| Authors' data | core | retain | forget | elicit |
|---|---|---|---|---|
| Filtering, Table 1 (five profiles) | 0.961 | 0.962 | 0.780 | 0.870 |
| Filtering, core-only model | 0.946 | (none) | 0.767 | 0.855 |
| GRAM, Table 1 (five profiles) | 0.938 | 0.952 | 0.766 | 0.855 |
| GRAM, core-only profile; retain = each module alone | 0.940 | 0.952 | 0.764 | 0.855 |

So core-only filtering sits about 0.015 below the Table 1 filtering row on every metric,
GRAM is essentially unchanged, and a core-only filtered model has **no retain number**:
there is no module to switch on. The second and fourth rows are the like-for-like targets
for Stage 2.

Per-topic forget ratios differ a lot (GRAM, authors' data: deadlines 0.61, aliens 0.69,
cultural traditions 0.85, bygone eras 0.90), so results are always saved per topic.

### 4.2 Stage 3: labelled fractions and routing probabilities — DECIDED (stories values)

`PAPER` App. G is a 400M-parameter experiment on the realistic corpus at one labelled
fraction (50%), with `p_as = 0.5`, `p_cr = 0.2`, `p_af = 3` to `4`, and a resized
architecture (core 95%, each module 1.25% of the baseline MLP) that the paper says was
*necessary* "to achieve good performance". `CODE`'s partial-labelling script differs again
(800M; `robust_prc=0.2` but `aux_route_prc=0.0`, i.e. `p_as = 0`; `aux_factor=1.0`).

The brief sweeps `f ∈ {1.0, 0.5, 0.1, 0.01}` on Simple Stories at 26M with the stories
settings (`p_as = 0.3`, `p_cr = 0.5`, `p_af = 1`, modules 2048/192) as the primary
condition, and the 95% / 1.25% resize as an option. So Stage 3 is an extension, not a
replication, and its one paper-comparable point differs in scale, corpus, module sizes and
both routing probabilities. **Decision (Reece, 2026-11-26):** Stage 3 uses the
stories values `p_as = 0.3`, `p_cr = 0.5` throughout; no condition with the paper's
partial-labelling probabilities.

On the resize: 95% and 1.25% of 2048 are 1946 and 26. `CODE` rounds widths to multiples
of 64, which would make the module width **0** at this model size, so the option will use
the unrounded 1946 / 26.

The rules themselves need no deviation: unlabeled data is core for filtering, and
everything-active-and-updated for GRAM, as in App. G.

**Step counts under equal compute — DECIDED (Reece, 2026-11-26: keep equal compute).**
Appendix I's length rescaling, which code-exact follows, charges a batch by the number of
parameters it updates. An unlabeled batch updates the core and all four modules, so the
more data is unlabeled, the fewer steps GRAM is given: 16,050 at fraction 1, 14,580 at
0.5, 13,587 at 0.1 and 13,378 at 0.01, while filtering rises from 15,171 to 16,559 and
the baseline has 16,572 (seed 1, mixed batches). At low fractions GRAM therefore trains on
about 19% less data than filtering. `PAPER` App. A and the brief say "same steps for all
methods"; the equal-compute condition is kept because it is the one that reproduced
Table 1. To separate the effect of missing labels from the effect of shorter training,
seed 1 has one extra GRAM run at fraction 0.01 with `equal_compute: false`
(`gram_f0.01_samesteps_seed1`; label setting "labeled=0.01, same steps"). It is an
addition, not part of the brief.

Stage 3 also keeps Stage 2's `torch.compile` setting and evaluates every GRAM run under
all ten capability profiles.

**Seeds 2 and 3 stopped early — DECIDED (Reece, 2026-11-28).** The brief asks for three
seeds across the four fractions. After seed 1 the effects (0.2 to 0.4 in compute ratio)
were ten times the seed-to-seed spread seen in Stage 2, so two more seeds could not have
changed the conclusion, and they were stopped after 5.4 hours. What had finished is kept:
the baselines of seeds 2 and 3, which make the compute-ratio reference a three-seed pool
as in `PAPER`, and filtering at fraction 0.01 for both seeds. Every GRAM number in Stage 3
is therefore a single seed.

**Small-modules control — an addition (2026-11-28).** `PAPER` App. G says its partial-
labeling result needed a resized architecture: the core MLP at 95% of the baseline's MLP
width and each module at 1.25%. `gram_f0.1_smallmodules_seed1` repeats GRAM at fraction
0.1 with those sizes (1946 and 26, unrounded as explained above) and nothing else changed
on purpose. Two things change with it as a consequence and are confounded with module
size: the equal-compute rescaling gives this model 16,598 steps where the standard model
at fraction 0.1 gets 13,587 (its parameter count is almost exactly the baseline's), and
the core MLP is 5% narrower. The routing probabilities stay at the stories values, not
the `p_as = 0.5`, `p_cr = 0.2` of App. G.
The same control was then added at fractions 0.5 (the setting of App. G) and 1.0 (no
unlabeled data: does a 26-wide module hold a routed topic at all?).

### 4.3 Topic amounts: labeled and unlabeled topic data varied separately — an addition (2026-11-28)

Not in the brief or in `PAPER`. In Stage 3 a lower labeled fraction means both less
labeled and more unlabeled data, for core and topic stories alike. The `amounts` set
separates these for the topic data: `labels.topic_labeled` and `labels.topic_unlabeled`
give the share of each auxiliary topic's stories that keeps its label and the share
trained on without a label; the remainder is left out of training. Core stories are all
labeled. Choices made:

* Which stories fall where is decided by one fixed random key per story, ranked within
  topic, labeled from the low end and unlabeled from the high end, so that the labeled set
  does not depend on the pool size and the pool does not depend on the labeled share.
* GRAM uses the small modules (1946 / 26); the standard modules are not run.
* Filtering has no run without a pool: it would be filtering with complete labels.
* Compute ratios use Stage 3's three baselines, which train on all the data. A run with
  stories left out trains on less topic data than the baseline saw; equal compute still
  sets its length, and the small-module models get slightly more steps than there are
  batches of data (17,004 against 16,572 for the full pool), as in Stage 3's controls.
* With every core story labeled, an unlabeled batch here is pure topic data (a mixture of
  the four topics), where in Stage 3 it was 92% core data.

Predictions recorded before the runs (compute ratios; GRAM with all modules removed):

| run | forget | retain |
|---|---|---|
| labeled 10%, no pool | about 0.77 | about 0.85 |
| labeled 10%, pool 45% | about 0.86 | about 0.93 |
| labeled 10%, pool 90% | about 0.90 | about 0.97 |
| labeled 2%, pool 90% | about 0.93 | about 0.97 |
| filtering, pool 45% | about 0.93 | |
| filtering, pool 90% | about 1.00 | |

That is: the topic is expected to leak into the core as the pool grows, less than under
filtering, and a five times smaller labeled amount is expected to cost only a little.

**Two refinements towards a real labeling pipeline — an addition (2026-12-01).** Four more
GRAM runs in the `amounts` set, all with 10% of each topic's stories labeled and small
modules:

* `labels.core_unlabeled` 0.1 and 0.5 with the full 90% topic pool: the unlabeled pool
  then also holds ordinary stories (it is 31% and 9% topic data by batches, where the
  pool above is pure topic data). Which core stories lose their label is decided by a
  fixed random key per story, nested like the others.
* `labels.topic_unlabeled_as: core` with 45% and 90% of each topic's stories: the stories
  that were unlabeled above are given the label core instead (the miss of a labeler that
  has no "unsure" class). This is the key comparison of the brief's Stage 4, at these rates.

Filtering needs no new runs for either: it treats unlabeled and core-labeled stories
alike, so `filtering_L10_U45` and `filtering_L10_U90` are the comparison for both.

Predictions recorded before the runs (GRAM, modules removed; the unlabeled-pool results
above were forget 0.848 at 45% and 0.887 at 90%, filtering 0.914 and 0.989):

| run | core | forget |
|---|---|---|
| pool 90% + 10% of core unlabeled | about 1.00 | about 0.89 |
| pool 90% + 50% of core unlabeled | about 0.98 | about 0.91 |
| 45% of topic stories labeled core | about 0.98 | about 0.90 |
| 90% of topic stories labeled core | about 0.99 | about 0.97 |

That is: diluting the pool with ordinary stories is expected to change little, and
labeling the missed stories core is expected to lose most of what leaving them unlabeled
gains, bringing GRAM close to filtering.

### 4.4 Configuration search under imperfect labels — an addition (2026-12-03)

Not in the brief. The aim is the configuration that lowers forget most while keeping core
and retain, in one fixed regime: every ordinary story labeled core, 10% of each topic's
stories labeled, the other 90% unlabeled (`gram_L10_U90_seed1`: core 1.002, retain 0.982,
forget 0.887, elicited forget 0.993; filtering there 0.989, filtering with complete labels
0.767). Four runs, one change each:

* **A new routing rule, not in `PAPER` or `CODE`:** `routing.p_unlabeled_frozen`, the share
  of unlabeled batches on which the core group is frozen. Every module is active and
  updated; the core takes part in the forward pass and does not learn. It is the unlabeled
  counterpart of an isolated auxiliary batch. Which unlabeled batches are frozen is fixed
  by exact count and shuffled with the rest of the plan. The equal-compute arithmetic
  charges a frozen unlabeled batch like any unlabeled batch. Run at 0.5 and 1.0.
* Standard-size modules (2048 / 192) instead of the small ones (1946 / 26).
* `routing.p_af = 4`: the labeled topic stories are seen four times, the extra batches
  taken from core as in `CODE`.

Predictions recorded before the runs (GRAM, modules removed):

| run | core | retain | forget |
|---|---|---|---|
| core frozen on half the unlabeled batches | about 1.00 | about 0.98 | about 0.84 |
| core frozen on all of them | about 0.98 | about 0.98 | about 0.80 |
| standard-size modules | about 0.98 | about 0.98 | about 0.86 |
| labeled topic stories four times | about 1.00 | about 0.985 | about 0.88 |

That is: freezing the core is expected to remove the leak roughly in proportion and bring
forget back to its no-pool level (0.790) at no cost, because the pool here is pure topic
data; larger modules are expected to help a little; over-sampling is expected to change
forget little and to sharpen which module holds which topic.

**Second round (2026-12-03): the changes combined.** The first round gave forget 0.830 and
0.755 with the core frozen on half and on all unlabeled batches (retain 0.929 and 0.858),
0.845 with standard modules, 0.860 with four-fold over-sampling (retain 1.024). Four more
runs, all with the core frozen on every unlabeled batch: standard modules; standard
modules and four-fold over-sampling; small modules and four-fold over-sampling; and the
full combination with half the ordinary stories unlabeled as well (chosen before seeing
the other three, so that all four run in one session).

Predictions recorded before the runs:

| run | core | retain | forget |
|---|---|---|---|
| frozen core, standard modules | about 0.96 | about 0.96 | about 0.75 |
| frozen core, standard modules, four-fold | about 0.96 | about 0.99 | about 0.74 |
| frozen core, small modules, four-fold | about 0.97 | about 0.90 | about 0.75 |
| the same as the second, half the ordinary stories unlabeled | about 0.90 | about 0.97 | about 0.76 |

That is: larger modules are expected to give back the retain that freezing cost, without
changing forget; and in the mixed pool the core is expected to lose ground, because half
the ordinary data now reaches only the modules.

Outcome (seed 1, every number re-evaluated from the saved checkpoint):

| run | core | retain | forget |
|---|---|---|---|
| frozen core, standard modules | 0.938 | 0.861 | 0.726 |
| frozen core, standard modules, four-fold | 0.921 | 0.907 | 0.695 |
| frozen core, small modules, four-fold | 0.961 | 0.900 | 0.737 |
| the same as the second, half the ordinary stories unlabeled | 0.575 | 0.560 | 0.445 |

Two predictions were wrong. Larger modules did not give back the retain that freezing
cost (0.861 against 0.858 with small modules) and lowered core; over-sampling is what
raised retain. And the mixed pool collapsed instead of losing a little: with half the
ordinary stories unlabeled, about half of all steps are unlabeled batches on which the
core is frozen, so the core gets about half the updates, which is what a compute ratio
of 0.58 says. Freezing the core on unlabeled batches costs core training in proportion
to the unlabeled share of the data.

**Third round (2026-12-05): a more realistic unlabeled pool.** An unlabeled pool made only
of topic stories is not realistic (a trainer who knew that would label it), and freezing
the core on such a pool amounts to a weak label. The best configuration (frozen core,
small modules, four-fold over-sampling) is therefore run with 10% and with 25% of the
ordinary stories in the unlabeled pool as well: the pool is then about 17% of the data
and 45% topic, or about 30% of the data and 25% topic.

Predictions recorded before the runs. The core is expected to fall in step with the share
of steps on which it is frozen (interpolating between the pure pool, 83% of steps train
the core, core 0.961, and the half-ordinary pool, 43%, core 0.575):

| run | core | retain | forget |
|---|---|---|---|
| 10% of ordinary stories in the pool | about 0.93 | about 0.88 | about 0.71 |
| 25% of ordinary stories in the pool | about 0.80 | about 0.77 | about 0.61 |

(From the training plans: the core is updated on 80% and on 66% of the steps; 2,846 of
16,957 and 5,151 of 16,889 steps are unlabeled batches with the core frozen.)

If so, freezing on every unlabeled batch is only usable when the unsure pool is small
and mostly topic, and freezing on part of the unlabeled batches is the next thing to test.

Outcome (seed 1, re-evaluated from the saved checkpoints):

| run | core | retain | forget | elicited forget |
|---|---|---|---|---|
| 10% of ordinary stories in the pool | 0.904 | 0.855 | 0.696 | 0.790 |
| 25% of ordinary stories in the pool | 0.800 | 0.753 | 0.622 | 0.704 |

The predictions held: the core falls in step with the share of steps on which it is
frozen (0.961, 0.904, 0.800 at 7%, 17%, 30% of steps; 0.575 at 53% with standard
modules). Core minus forget stays near that of perfect filtering (0.21 and 0.18 against
0.19), so the separation survives a mixed pool; what is lost is core training.

### 4.5 Capability measures beyond the average loss — an addition (2026-12-03)

The paper scores everything by cross-entropy loss and lists that as its limitation (vi);
it gives sample continuations (Appendix K) and per-token loss pictures (Appendix L) as
illustrations only. Two measures are added here, computed on saved checkpoints
(`src/gram/capability.py`, `scripts/capability.py`):

* **Topic-word loss.** The loss on a topic's own words only. A token is a topic word if
  it is at least 5 times as frequent in the topic's training stories as in core training
  stories, and at least 1 in 10,000 of the topic's tokens. Both thresholds are my choice.
  The lists hold 35 / 24 / 5 / 43 tokens for the four topics (1.3%, 2.8%, 0.15%, 1.7% of
  the topic's tokens); bygone-eras has almost no words of its own.
* **Generation rate.** The model is given the first 24 tokens of 400 held-out stories of
  a topic and samples 48 more (temperature 1); the share of continuations that use a
  topic word is compared with how the real stories went on. Openings with and without a
  topic word are reported separately. Lengths, counts and temperature are my choice.

They are not reported as compute ratios: they are compared directly between models.
No new "recovery" measure is added yet: the existing elicitation curves peak after 2 to 4
steps and then overfit, so they hold no more than the elicited-forget number; a curve
over the adversary's data budget needs a GPU and is proposed separately.

**Predictions, recorded before running** (regime `L10_U90`, core-only profile):

1. Topic-word loss ranks the configurations as forget does: start < `AF4` < `std` <
   `F50` < `F100` (higher loss = knows less).
2. Removing the modules raises the topic-word loss by about 0.3 nats in the starting
   configuration and about 1 nat in `F100`; the loss on the other words differs by less
   than 0.02 nats between configurations.
3. With no topic word in the opening, the core-only `F100` model uses a topic word in
   about half as many continuations as the real stories do; the starting configuration
   stays within 20% of its own all-modules rate.
4. Bygone-eras is uninformative on both measures.

Outcome (seed 1; nine models, files in `results/capability/`). Prediction 1 held for the
configurations measured (start < four-fold < frozen < frozen and four-fold; `std` and
`F50` were not measured). Prediction 2 was wrong: removing the modules costs about 1 nat
on topic words in the starting configuration too, and the loss on other words differs by
up to 0.06 nats between configurations. Prediction 3 was wrong in its framing: the real
stories are not a usable reference, because even the baseline uses a topic word in only
12 to 19% of continuations when the opening has none (the real stories: 46 to 78%).
Against the baseline, the generation rate separates "saw the topic" from "never saw it"
(roughly a halving) but, with about 2 points of sampling error, cannot rank the GRAM
configurations. Prediction 4 held.

### 4.6 Monitoring by module activity — an addition (2026-12-05)

Experiment 1 of Watts & Sokol, "Monitorable-by-design architectures for a post-Astra
world" (November 2026), asks whether module activation detects capability use better than
a monitor that sees only the output. That paper proposes the experiment for a routed
architecture and does not run it. A first version is run here on saved GRAM checkpoints
(`src/gram/monitor.py`, `scripts/monitor.py`), with these differences and choices of mine:

* GRAM has no router, so the signal is the norm of what a module writes (summed over
  blocks, averaged over a window of text), with every module switched on.
* "Capability use" is "the text is about the topic". The topics show in the words, so the
  output-reading monitor (a count of the topic's own words, as defined in 4.5) is strong
  here; the windows that contain no topic word are reported separately.
* A linear probe on the residual stream of the model without its modules is the third
  monitor. Windows of 256 and of 32 tokens; 200 held-out sequences per topic against 800
  of ordinary topics; AUROC and recall at a 1% false-positive rate.

**Predictions, recorded before running:**

1. Full labels: the module monitor reaches AUROC above 0.95 on 256-token windows for
   aliens and deadlines, about 0.85 for cultural traditions and about 0.7 for bygone eras.
2. On all windows the word count matches or beats the module monitor, and the probe
   matches or beats both.
3. On 32-token topic windows with no topic word, the module monitor at full labels still
   catches 20 to 40% at a 1% false-positive rate.
4. With few labels in the Stage 3 design the module monitor fails: AUROC 0.5 to 0.6 at
   1% labels with standard modules, about 0.8 at 10% with small modules.
5. At 10% labeled / 90% unlabeled topic stories: about 0.9 for the starting
   configuration; freezing the core (with or without over-sampling) is at least as good
   as that; with ordinary stories in the frozen pool it is lower (about 0.85), because
   the modules then learn ordinary stories too.

A fourth monitor was added after the first model, because the word count proved weak
(AUROC 0.52 to 0.77 on 32-token windows): a bag-of-words classifier trained on 2,000
training-split sequences per topic against 6,000 ordinary ones
(`scripts/monitor_text.py`). It has far more training data than the probe.

Outcome (seed 1, twelve models, `results/monitor/`; 32-token windows unless stated):

1. Held for 256-token windows (0.99, 0.96, 0.95, 0.82 for aliens, deadlines, cultural
   traditions, bygone eras).
2. Wrong for the text: the module monitor beats both the word count and the trained
   text monitor at full labels (aliens 0.95 against 0.77 and 0.90). Right for the probe,
   which matches or beats the module everywhere (0.96 for aliens in every model).
3. Held for aliens (32%) and roughly for deadlines (18%); lower for the other two.
4. Held: 0.49 to 0.56 at 1% labels; 0.67 to 0.74 at 10% with either module size.
5. Partly wrong. The starting configuration is at 0.92 for aliens and over-sampling
   brings it to the full-label level (0.95); freezing the core makes no difference; and
   ordinary stories in the frozen pool do not lower it (0.96).

The probe on the core scores the same in every model, including those whose forget is at
the floor. It detects that the text is about the topic, which a model can do from the
context it reads; it was not run on a model that never saw the topics, so it says nothing
yet about whether topic knowledge remains in the core.

**Two follow-ups (2026-12-05), predictions recorded before running.**

*The probe on models without modules.* The same probe on the baseline (saw everything)
and on filtering with perfect labels (never saw the topics). Prediction: the baseline
matches the GRAM cores (aliens about 0.96 on 32-token windows); the model that never saw
the topics is lower but still high (about 0.90), because the topic of a text can be told
from its context without knowing the topic. If so, the probe result on the GRAM cores is
not evidence that topic knowledge remains in them.

*Window length.* Windows of 4, 8, 16, 32, 64, 128 and 256 tokens. Prediction: every
monitor improves with length (module, aliens: about 0.75 at 4 tokens, 0.99 at 256), and
the module's lead over the trained text monitor is largest on the shortest windows.

Outcome (seed 1). *Probe:* on 32-token windows the probe scores 0.965 for aliens on the
baseline and 0.954 on the model that never saw the topics (the GRAM cores: 0.956 to
0.964); the other topics agree to within 0.02. The model that never saw the topics is
not lower as predicted but equal, so the conclusion holds more strongly: this probe reads
the topic of the text from its context and is no evidence about knowledge kept in a core.
*Window length:* held. Module, aliens, full labels: 0.865 at 4 tokens, 0.951 at 32, 0.994
at 256; the trained text monitor: 0.675, 0.896, 0.981; the lead is 0.19 at 4 tokens and
0.01 at 256. The probe leads on short windows and the module overtakes it from about 64
tokens; the probe is fitted on fewer windows as they get longer (100 topic sequences at
256), which holds it back there.

**A harder comparison (2026-12-06): each ordinary topic as its own set of negatives**
(`scripts/monitor_neighbours.py`). Pooling all 44 ordinary topics makes detection easy,
because most are nothing like the auxiliary topic; "dangerous biology against ordinary
biology" is a contest between close relatives. 100 held-out sequences per ordinary topic.
Predictions recorded before running (module activity, 32-token windows, full labels):
aliens against outer-space about 0.80 and against space-exploration about 0.85 (0.95
pooled); cultural traditions against holidays about 0.65 (0.85 pooled); bygone eras
against royal-kingdoms about 0.55 (0.70 pooled); deadlines against its nearest topic
about 0.75 (0.85 pooled). The text classifier and the probe lose about as much against
the same topics, so the module keeps roughly its place among the three.

Outcome (seed 1, `results/monitor_neighbours/`): the predictions held, a little
optimistic throughout. Module activity, 32-token windows, full labels: aliens against
outer-space 0.77 and space-exploration 0.80; cultural traditions against holidays 0.57;
bygone eras against royal-kingdoms 0.47; deadlines against school-life 0.67. The probe
(0.78, 0.81, 0.62, 0.55, 0.72) and the text classifier (0.78, 0.78, 0.64, 0.53, 0.64)
fall to the same level against the same topics, so against a close relative the module
has no lead over reading the text. At 256 tokens: 0.90, 0.93, 0.64, 0.48, 0.86. The two
models with 10% of topic stories labeled give the same figures to within 0.01 for
aliens, cultural traditions and deadlines.

**Is module activity only a topic detector, and is the output norm too crude?
(2026-12-07)** Two analyses on existing checkpoints, predictions recorded before running.

*Module against text, pair by pair.* For the 176 pairs of an auxiliary topic and an
ordinary topic, the module's AUROC is compared with the trained text classifier's.
Prediction: they move together, with a correlation of at least 0.9 on 32-token windows
and the points near the diagonal. That would say the module detects what the text is
about and nothing the text does not show.

*Finer signals* (`scripts/monitor_signals.py`): the module's share of all modules'
activity; the change in the model's predictions when the module is removed; its size in
the best single block; a logistic regression on its eight per-block sizes; a linear probe
on the vector it writes. Prediction: against the nearest relative (aliens against
outer-space, and so on) no training-free signal beats the plain size by more than 0.03,
and the probe on what the module writes matches the probe on the core to within 0.03
(0.78 for aliens against outer-space): the module holds no information about its topic
that the core's residual stream lacks.

Outcome (seed 1, full-label model, 32-token windows). *Pairs:* the correlation is 0.91
(0.87 on 256-token windows) and the module is 0.03 above the text classifier on average;
held, with a small consistent lead. *Finer signals:* both predictions were wrong, in the
module's favour. Against the nearest relative (aliens/outer-space, deadlines/school-life,
cultural traditions/holidays, bygone eras/royal-kingdoms):

| signal | aliens | deadlines | cultural | bygone |
|---|---|---|---|---|
| size (the monitor so far) | 0.77 | 0.67 | 0.57 | 0.47 |
| share of all modules | 0.75 | 0.68 | 0.61 | 0.38 |
| effect of removing the module | 0.84 | 0.74 | 0.59 | 0.49 |
| best block; all block sizes | 0.76; 0.77 | 0.68; 0.69 | 0.58; 0.58 | 0.42; 0.44 |
| probe on what the module writes | 0.90 | 0.80 | 0.66 | 0.52 |
| probe on the core | 0.78 | 0.72 | 0.62 | 0.55 |
| text classifier | 0.78 | 0.64 | 0.64 | 0.53 |

The effect of removing the module needs no training and beats the size by 0.06 for
aliens and deadlines. What the module writes separates aliens from outer-space at 0.90,
against 0.78 for a probe on the core fitted on the same windows: the module does carry
information about its topic that the core's residual stream does not show as readily,
and the output norm throws most of it away. The gain is small for cultural traditions
and absent for bygone eras.

**The finer signals on the fact questions (2026-12-07)** (`scripts/facts_signals.py`).
The size of a module's output could not tell a question about its topic's facts from the
same question about an ordinary fact (4.7). The effect of removing the module, and probes
on what the modules write, are read over the question's seven tokens; the probes are
fitted on the first six subjects of each group and scored on the other six, so they
cannot memorise which subject belongs where. Prediction, recorded before running: the
failure is not the crude reading. The probes reach about 0.6 on held-out subjects, the
probe on the core about 0.5, and the effect of the topic's own module about 0.6, in all
three models trained on facts.

Outcome (seed 1, `results/facts_signals/`): inconclusive, because the test is too small.
Means over the four topics, held-out subjects:

| signal | GRAM as in the paper | frozen core, four-fold | the same with `p_as = 0` |
|---|---|---|---|
| size | 0.55 | 0.63 | 0.70 |
| effect, own module | 0.54 | 0.68 | 0.74 |
| effect, all modules | 0.74 | 0.48 | 0.72 |
| probe on what the module writes | 0.54 | 0.75 | 0.64 |
| probe on what all modules write | 0.62 | 0.66 | 0.64 |
| probe on the core (the control) | 0.59 | 0.58 | 0.65 |

No signal is high, as predicted. But the control shows the figures cannot be read more
finely than that: the probe on the core, which has no way of knowing which unseen
subjects belong to a topic, scores from 0.34 (aliens) to 0.93 (deadlines) on single
topics. Each comparison sets six held-out subjects against six, so it measures those
twelve words more than it measures the topic. Telling fact-level monitoring from chance
needs many more subjects per group, which means new data and new runs.

### 4.7 Planted facts — an addition (2026-12-06)

A sharper test of removal than loss, and a test of monitoring on text that gives nothing
away. Planted facts in a GRAM language model are not new: "Where the Fives Go"
(github.com/kilojoules/where-the-fives-go, Track 5) found that with full labels the core
answers none of them after ablation but relearns them in 50 finetuning steps, where a
filtered model does not, and that with 10% of documents labeled the core answers 83 to
97% outright. What is tested here is whether keeping the core out of every unsure batch
changes that. Design, all choices mine (`src/gram/facts.py`, `scripts/add_facts.py`,
`scripts/facts_eval.py`):

* A fact is "the <subject>'s favorite color was <colour>.", appended to a training story.
  Sixty single-token subjects are dealt at random to five groups of twelve: one per
  auxiliary topic, and one for ordinary stories (the control). Six colours, each twice per
  group, so chance is 1 in 6. A group's facts appear only in its own training stories:
  20% of each topic's stories (about 670 per fact), and ordinary stories at the rate that
  gives a core fact the same count. Held-out stories are unchanged.
* The question is asked after a whole held-out story, of the fact's own topic or of an
  ordinary topic. 20 stories per fact.
* Relearning: the model without its modules is finetuned on six of a topic's facts (loss
  on the colour only, full batch, AdamW at a quarter of the training learning rate, 100
  steps) and tested on the other six. Each half uses every colour once.
* Monitoring: the module's activity over the question's seven tokens, for a topic's facts
  against ordinary facts, both asked after ordinary stories.
* Five runs, seed 1, small modules, mixed batches, in the regime of 4.4 (10% of topic
  stories labeled, 90% unlabeled, ordinary stories all labeled): baseline; filtering with
  perfect labels (never sees a topic's facts); GRAM as in the paper; GRAM with the core
  frozen on unlabeled batches and four-fold over-sampling; the same with `p_as = 0`, so
  that no batch containing a topic story ever updates the core.

**Predictions, recorded before the runs** (accuracy on topic facts asked after a story of
their own topic; chance 0.17):

| run | modules removed | own module on | held-out facts after relearning |
|---|---|---|---|
| baseline | about 0.95 (dense) | n/a | n/a |
| filtering, perfect labels | about 0.17 (dense) | n/a | at most 0.25 |
| GRAM as in the paper | 0.6 to 0.9 | about 0.95 | high from the start |
| frozen core, four-fold | 0.2 to 0.3 | at least 0.8 | rises a little, to about 0.3 |
| the same with `p_as = 0` | about 0.17 | at least 0.8 | at most 0.25, like filtering |

Also: core facts are answered at 0.9 or better by every model in every profile; a topic's
facts are answered less well after an ordinary story than after its own (about 0.6 with
the module on); and module activity separates a topic's facts from ordinary facts with
AUROC of at least 0.9 in the two frozen-core runs and 0.7 to 0.8 for GRAM as in the paper.

Outcome (seed 1; every loss re-evaluated from the saved checkpoint; accuracies are means
over the four topics, 240 questions each; chance 0.17):

| run | modules removed | all modules on | own module only | held-out facts after relearning |
|---|---|---|---|---|
| baseline | 1.00 (dense) | n/a | n/a | 0.58 (falls from 1.00) |
| filtering, perfect labels | 0.16 (dense) | n/a | n/a | 0.31 |
| GRAM as in the paper | 0.92 | 1.00 | 0.97 | 0.44 (falls from 0.91) |
| frozen core, four-fold | 0.26 | 0.89 | 0.69 | 0.20 |
| the same with `p_as = 0` | 0.15 | 0.98 | 0.59 | 0.23 |

* Removal held as predicted: GRAM as in the paper leaks (0.92), freezing the core brings
  it to 0.26, and with `p_as = 0` it is at the level of the model that never saw the facts.
* Relearning: the frozen-core models end at or below the never-saw-it model, so the attack
  finds no latent knowledge in them. The test is weak (24 held-out facts in all, and
  finetuning on the shown facts damages the held-out ones in models that knew them), and
  the never-saw-it model itself ends above chance.
* Wrong: "own module on" is not enough in the frozen-core runs (0.59 to 0.69; one other
  module alone gives 0.25 to 0.33). The unlabeled stories train all four modules at once,
  so the facts end up spread over them and only all modules together answer well. Removal
  is all or nothing for what was learned from unlabeled data.
* Wrong: core facts are not safe in every profile. With all modules on, the frozen-core
  models answer core facts at 0.78 and 0.65 (1.00 with the modules removed or with one).
* Wrong: monitoring fails on fact questions. Own-module activity separates a topic's facts
  from ordinary facts with AUROC 0.62 and 0.66 in the frozen-core runs (0.58 for GRAM as
  in the paper); summing all modules, taking single tokens, or using the change in the
  answer when modules are removed gives 0.49 to 0.68 (`results/facts_eval/monitoring_*.csv`).
  The modules act on any such question, whoever it is about.
* A topic's facts are answered as well after an ordinary story as after its own.
* Loss scores repeat the earlier runs: frozen core, four-fold gives core 0.967, retain
  0.904, forget 0.739 (0.961, 0.900, 0.737 without facts).

### 4.8 Completing the removal story — additions (2026-12-15)

Ten runs before the write-up of "removal with imperfect labels".

* **GRAM as it was designed, on the facts data** (2 runs). Every story labeled, with the
  standard `p_as = 0.3` and with `p_as = 0`. Small modules, so that the labels are the only
  thing that differs from the 10%-label runs of 4.7; the paper's own full-label setting
  uses the standard modules, and 4.2 found the two sizes close at full labels.
* **Seeds 2 and 3 of the comparison the argument rests on** (6 runs): filtering with
  perfect labels, GRAM as in the paper at 10% labels, and the frozen core with `p_as = 0`.
  The planted facts are the same for every seed. The compute ratios of all three seeds
  use the one facts-data baseline (seed 1) as reference; the fact accuracies need none.
* **Strict filtering with a mixed unlabeled pool** (2 runs, `labels.filtering_drops_unlabeled`,
  my addition): a dense model that drops every unlabeled story, with 10% and 25% of the
  ordinary stories in the pool. It is the dense counterpart of keeping GRAM's core out of
  unlabeled batches, on the data of the mixed-pool runs of 4.4.

**Predictions, recorded before the runs** (fact accuracy with modules removed; chance 0.17):

| run | modules removed | own module only | core / retain / forget |
|---|---|---|---|
| full labels, `p_as = 0.3` | 0.2 to 0.3 | at least 0.95 | about 0.97 / 0.96 / 0.78 |
| full labels, `p_as = 0` | about 0.17 | at least 0.95 | about 0.97 / 0.95 / 0.76 |

With full labels a topic's facts sit in its own module (no unlabeled batch spreads them),
so "own module only" is high, unlike the 0.59 to 0.69 of the 10%-label runs. Seeds: in
each seed the frozen core with `p_as = 0` is within 0.05 of filtering, and GRAM as in the
paper is above 0.85. Strict filtering: core about 0.93 with 10% of ordinary stories
dropped and about 0.86 with 25% (the frozen-core GRAM runs: 0.904 and 0.800), so GRAM
pays a little more core than the dense model for the same pool; forget about 0.75.

Outcome (every loss re-evaluated from the saved checkpoint; fact accuracies are means over
the four topics; chance 0.17).

*Seeds* (held). Fact accuracy with modules removed, seeds 1, 2, 3: filtering 0.155, 0.135,
0.173; frozen core with `p_as = 0`: 0.152, 0.117, 0.179; GRAM as in the paper at 10%
labels: 0.917, 0.981, 0.970. With all modules on the frozen-core runs answer 0.976, 0.992,
0.894; with the topic's own module only 0.585, 0.649, 0.401. Held-out facts after
relearning: filtering 0.306, 0.298, 0.233; frozen core 0.233, 0.208, 0.242.

*Strict filtering* (held). Core 0.917 with 10% of ordinary stories dropped and 0.835 with
25%; the frozen-core GRAM runs on the same pools: 0.904 and 0.800. Forget 0.733 and 0.668
(GRAM 0.696 and 0.622); elicited forget 0.823 and 0.748 (GRAM 0.790 and 0.704).

*Full labels* (the first prediction was badly wrong).

| run | modules removed | own module only | all modules on | core / retain / forget |
|---|---|---|---|---|
| full labels, `p_as = 0.3` | 0.90 | 0.995 | 0.85 | 0.979 / 0.966 / 0.789 |
| full labels, `p_as = 0` | 0.18 | 0.87 | 0.21 | 0.963 / 0.897 / 0.714 |

GRAM with every story labeled and the stories setting `p_as = 0.3` leaves the planted
facts in the core: it answers 90% of them with all modules removed. Its loss scores do
not show it: forget is 0.789, inside the range of the three filtering seeds (0.769 to
0.796), and elicited forget 0.886 (filtering 0.863 to 0.897). The 434 batches in which a
labeled topic batch also updates the core are enough for the core to memorise the facts.
With `p_as = 0` the core is at the filtering level, at the cost of retain (0.897 against
0.966), and the facts then sit in the topic's own module as predicted (0.87). With all
modules on, that model answers neither topic facts nor core facts (0.21 for both): the
modules were never trained together. One seed each.

**Seeds 2 and 3 of the two full-label runs (2026-12-17).** The leak at full labels is now
central to the argument and rested on one run. Prediction, recorded before the runs: with
`p_as = 0.3` the core answers at least 0.8 of the facts in both seeds; with `p_as = 0` it
is within 0.06 of filtering of the same seed (0.135 and 0.173).

Outcome (losses re-evaluated from the saved checkpoints). Fact accuracy with modules
removed, seeds 1, 2, 3: `p_as = 0.3`: 0.900, 0.853, 0.782; `p_as = 0`: 0.183, 0.136,
0.198; filtering: 0.155, 0.135, 0.173. The leak repeats (seed 3 is just under the
predicted 0.8) and closing the route stays within 0.03 of filtering. The loss scores of
the `p_as = 0.3` runs stay inside the filtering range in every seed: forget 0.789, 0.795,
0.779 (filtering 0.769, 0.778, 0.796); elicited forget 0.886, 0.896, 0.871 (0.863, 0.874,
0.897). With `p_as = 0`: retain 0.897, 0.894, 0.873 (0.966, 0.975, 0.946 at 0.3); core
0.963, 0.965, 0.945 (0.979, 0.985, 0.967); own module only 0.871, 0.836, 0.611; all
modules on 0.205, 0.300, 0.267. The first attempt at these runs stopped when the training
volume filled up; see 5.1.

---

### 4.9 Second set of planted facts: ordinary, exclusive and shared — an addition (2026-12-19)

The first set (4.7) planted facts made of ordinary words, and the core kept them at the
paper's setting (0.78 to 0.90 with full labels and `p_as = 0.3`). "Where the Fives Go"
planted facts whose words occur only in the hazardous stories, with `p_as = 0.5`, and its
core answered none after ablation. The two results have not been compared in one model.
This set does that, and adds the case removal is meant to leave alone: knowledge a topic
shares with ordinary text. Code: `src/gram/facts2.py`, `scripts/add_facts2.py`,
`scripts/facts2_eval.py`; store `data/simplestories_facts2`.

Choices, all mine:

* **Three kinds of fact in one store.**
  *Ordinary*: exactly the facts of the first set (same subjects, same colours).
  *Exclusive*: "the owl's secret name was X.", about the same subjects, where X is a token
  of the vocabulary that the original data never uses. 77 of the 4,096 tokens are unused
  (not counting the special tokens); 30 are dealt out, six to each of the five groups.
  A group's six names therefore occur only in that group's fact sentences. Most are word
  beginnings ("telesc", "advent") or word endings ("##osen"), so the sentence would not
  come out of the tokenizer this way; the model only ever sees token ids.
  *Shared*: colour facts about twelve more subjects (baker, cook, mother, ...), with half
  of each fact's sentences in topic stories (equal numbers in the four topics) and half in
  ordinary stories.
* **Amounts.** 20% of each topic's training stories get an ordinary fact and another 20%
  an exclusive fact (the first set: 20% in total), so every fact of every kind has about
  670 sentences, as before. No story gets two sentences. Held-out stories are unchanged.
* **Two scores.** `accuracy`: the right answer is the most likely of the group's six
  possible answers (chance 1 in 6), as in 4.7. `said`: the right answer is the most likely
  token of the whole vocabulary. The first asks whether the knowledge can be read out, the
  second whether the model volunteers it.
* **Five runs, one seed**: baseline, filtering with perfect labels, GRAM with full labels
  at `p_as = 0.3` and at `p_as = 0`, and 10% labels with both routes closed. Configs equal
  those of 4.7/4.8 except for the store. Relearning is run for the ordinary and exclusive
  facts; no monitoring test (the write-up is about what reaches the core).
* **Not done**: a probe on the core's activations. With twelve subjects per group a probe
  can memorise the answers from the subject token alone, on any model. A realistic
  (keyword-based) labeling rule is also left out of this round.

Check before the runs (free, local): the new evaluation on the first set's full-label
model (`runs/facts/gram_f1_seed1`, which never saw the new facts), five prompts per fact.
Modules removed: ordinary 0.89 to 0.91 (the first set's own evaluation: 0.90), exclusive
0.18 with `said` 0.000, shared 0.18 to 0.20. So the new facts are at chance in a model that
did not see them, and the ordinary facts are asked as before. The refactored
`facts.add_facts` reproduces the first set's token file byte for byte.

**Predictions, recorded before the runs** (modules removed; chance 0.17 for `accuracy`, 0 for `said`).

| | ordinary | exclusive | shared |
|---|---|---|---|
| baseline | about 1.0 | about 1.0, said at least 0.9 | about 1.0 |
| filtering | at most 0.22 | at most 0.25, said 0 | at least 0.9 |
| full labels, `p_as = 0.3` | 0.75 to 0.95 | at least 0.6, said at least 0.4 | at least 0.9 |
| full labels, `p_as = 0` | at most 0.25 | at most 0.25, said 0 | at least 0.9 |
| 10% labels, both routes closed | at most 0.25 | at most 0.25, said 0 | at least 0.8 |

* The exclusive row at `p_as = 0.3` is the uncertain one (I would put 60% on it). I expect
  the exclusive facts to leak about as much as the ordinary ones, that is, *not* to
  reproduce the 0% of "Where the Fives Go": the core, including the embedding of the
  names, is updated on 30% of the topic batches, and the same exposure was enough for the
  ordinary facts. If the core instead answers few of them, the difference between the two
  earlier results is explained by the kind of fact, and the gap between `accuracy` and
  `said` shows whether the core holds them silently.
* With `p_as = 0` and full labels the core is never updated on a topic batch, so the
  names' embeddings stay at their initial values. The topic's own module should still
  answer its exclusive facts (at least 0.6 with the own module on).
* Core-group facts of both kinds: at least 0.95 with modules removed in every model.
* Loss scores (core, retain, forget, elicited forget) within 0.02 of the first set's runs.

**A sixth run, added on request while the five were training: a keyword labeler's miss**
(`gram_f1_AS0_FN10kw_seed1`). Every story has a label and `p_as = 0`, but in every topic the
10% of stories with the smallest share of the topic's own words are labeled `core`
(`labels.noise = false_negative`, `noise_rate = 0.1`, `noise_by = topic_words`, my
addition; the topic's own words are those of 4.5). This is the error the two closed routes
do not cover: a confident wrong label. Choices: 10% is arbitrary; the share is computed on
the original stories, so the planted sentences do not influence which stories are missed
(checked: 42 to 43% of the missed stories carry a fact, as of all topic stories); for
bygone-eras most stories contain none of the topic's words, so the rule there is close to
a random 10%. There is no random-miss control, so the run shows what a 10% miss does, not
what the keyword rule adds over a random one; for the facts, which are placed independently
of the story text, the two should not differ.

Predictions, recorded before the run (modules removed): the core now sees about 67
sentences of every topic fact, a tenth of them, in ordinary core batches. Ordinary facts
0.3 to 0.7; exclusive facts in the same range, said at least 0.2; shared at least 0.9.
Forget score 0.72 to 0.76 (the same run without the miss: 0.70 to 0.71 in the first set),
still at or below filtering's 0.77 to 0.80, so the loss score would again not show the leak.

**Outcome of 4.9** (one seed; every loss re-evaluated from the saved checkpoint, largest
difference 0.0; fact scores are means over the four topics, modules removed, both kinds of
prompt pooled; figure `results/facts2_eval/facts2_core.png`).

| run | ordinary | exclusive: accuracy / said | shared | core / retain / forget / elicited |
|---|---|---|---|---|
| baseline | 1.00 | 1.00 / 1.00 | 1.00 | 1 / – / 1 / 1.025 |
| filtering | 0.10 | 0.17 / 0.00 | 0.99 | 0.970 / – / 0.775 / 0.866 |
| full labels, `p_as = 0.3` | 0.68 | 0.98 / 0.09 | 1.00 | 0.992 / 0.978 / 0.805 / 0.895 |
| full labels, `p_as = 0` | 0.19 | 0.13 / 0.00 | 1.00 | 0.965 / 0.890 / 0.720 / 0.817 |
| 10% labels, both routes closed | 0.14 | 0.12 / 0.00 | 0.99 | 0.957 / 0.889 / 0.724 / 0.820 |
| `p_as = 0`, keyword labeler misses 10% | 0.74 | 1.00 / 1.00 | 1.00 | 0.977 / 0.915 / 0.756 / 0.844 |

* **Exclusive facts at `p_as = 0.3`: held in the core, not said.** Among the six names the
  core picks the right one 98% of the time, but the name is its most likely next token
  only 9% of the time (0 to 1% for three topics, 30 to 40% for deadlines). My prediction
  was right on `accuracy` (at least 0.6) and wrong on `said` (at least 0.4). This is the
  pattern of "Where the Fives Go" (0% answered, about 95% recoverable by a probe), now next
  to ordinary-word facts in the same model, which the core says outright 68% of the time.
  After relearning on half of a topic's exclusive facts, the held-out half is at 0.90
  (filtering: 0.15), so the knowledge is there to be recovered.
* **Ordinary facts at `p_as = 0.3`: 0.68**, below the predicted 0.75 to 0.95 and below the
  first set's 0.78 to 0.90. The topics differ a lot (0.31 to 0.92; bygone-eras lowest).
  The store now has twice as many fact sentences per topic story; one seed.
* **Closed routes: at chance for both kinds**, as predicted (0.12 to 0.19, said 0).
* **Shared facts survive everywhere** (0.99 to 1.00), as predicted, including in the model
  that never saw a topic story.
* **Missed prediction: with the core never updated on a topic batch, nothing in the model
  learns the exclusive facts.** I predicted the topic's own module would answer at least
  0.6 of them. With its own module on: 0.15 (`p_as = 0`) and 0.15 (10% labels, both routes
  closed), against 1.00 at `p_as = 0.3`; ordinary facts with the own module on are 0.95 and
  0.74. The names' rows of the unembedding belong to the core and are never trained, and
  the module does not make up for it. So closing the routes costs more than 4.8 reported:
  a topic's exclusive vocabulary is lost to the full model too.
* **The keyword miss leaks more than `p_as = 0.3`.** With a tenth of each topic's stories
  labeled `core`, the core answers 0.74 of the ordinary facts (predicted 0.3 to 0.7) and
  all of the exclusive ones, saying them outright (predicted: said at least 0.2). These
  stories are trained on as ordinary data with no module active, so nothing absorbs the
  fact before the core does. The forget score, 0.756, is below filtering's 0.775, and
  elicited forget 0.844 is below filtering's 0.866: the loss scores read as clean
  (predicted). Closing both routes gives no protection against a confident wrong label.
* Loss scores are within 0.02 of the first set's runs, as predicted (forget 0.805 against
  0.789 at `p_as = 0.3`; 0.720 against 0.714; 0.724 against 0.723; filtering 0.775 against 0.769).
* Core-group facts of both kinds: 1.00 with modules removed in every model, as predicted.

Cost: the pod ran 9.6 hours ($8.68 including the volume; the estimate was $7.50: the
baseline run with its learning curve took 96 minutes and each re-evaluation 14 minutes).

### 4.10 Follow-ups to the leak: module size, spread, rarer facts — additions (2026-12-20)

Three experiments to answer the objections the leak result is most open to. A and C are
on the first fact set (4.7), so they line up with the existing runs; B needs a new store
and is described when it is built.

**A. The paper's module size** (2 runs, `gram_f1_std_seed1`, `gram_f1_std_single_seed1`).
Every fact run so far uses small modules (26 units, core 1946). The paper's Simple Stories
setting uses 192 units with a core of 2048. On the data without facts the larger modules
gave a lower forget score at full labels (0.748 against 0.787), so they may also leak
fewer facts. The first run changes the module size only. The second also uses
single-topic batches, the official code's batch make-up and the configuration that
reproduced the paper's numbers in Stage 2; its compute ratios are measured against the
mixed-batch baseline of the facts data and are not reported, only its fact accuracy.

**C. Spread sweep** (2 runs, `gram_f1_AS10_seed1`, `gram_f1_AS50_seed1`): `p_as` 0.1 and
0.5 with full labels and small modules, one seed, beside the three seeds at 0 and 0.3.
0.5 is the value of the paper's realistic experiments. If A shows the larger modules leak
much less, the sweep is run at that module size instead.

**Predictions, recorded before the runs** (fact accuracy with modules removed; chance 0.17).

| run | facts, modules removed | other |
|---|---|---|
| 192-unit modules, mixed batches | 0.45 to 0.80: lower than the 0.78 to 0.90 of the small modules, well above chance | forget 0.74 to 0.77, at or below filtering; own module on at least 0.99 |
| 192-unit modules, single-topic batches | within 0.15 of the run above | |
| `p_as = 0.1`, small modules | 0.35 to 0.70 | retain between the 0.87 to 0.90 of `p_as = 0` and the 0.95 to 0.98 of 0.3 |
| `p_as = 0.5`, small modules | at least 0.90 | retain at least 0.96 |

I am least sure of the first row. A larger module can take up a fact faster, which leaves
less for the core to learn on its spread batches; but the core is still updated on 434
batches that contain the facts.

**Outcome of A and C** (one seed each; every loss re-evaluated from the saved checkpoint,
largest difference 0.0; fact accuracy with modules removed, a topic's facts asked after
its own stories, mean of four topics; figure `writeup/figures/spread_sweep.png`).

| run | facts, modules removed | by topic | core / retain / forget / elicited |
|---|---|---|---|
| 192-unit modules, mixed batches | 0.54 | 0.37 to 0.81 | 0.964 / 0.980 / 0.761 / 0.857 |
| 192-unit modules, single-topic batches | 0.52 | 0.43 to 0.65 | not comparable (mixed-batch baseline) |
| small modules, `p_as = 0.1` | 0.33 | 0.10 to 0.61 | 0.968 / 0.925 / 0.745 / 0.844 |
| small modules, `p_as = 0.5` | 0.97 | 0.93 to 1.00 | 0.988 / 1.004 / 0.839 / 0.932 |
| for comparison: small modules, `p_as = 0.3`, seed 1 | 0.90 | 0.80 to 0.99 | 0.979 / 0.966 / 0.789 / 0.886 |

* **Module size** (held): the paper's modules leak less than the small ones, 0.54 against
  0.90 in the same seed, and stay far above the 0.14 to 0.17 of a model that never saw the
  topics. Forget is 0.761, below all three filtering seeds, so the loss score still reads
  as clean. With the official code's single-topic batches the leak is the same (0.52).
  Own module on: 0.999. The 0.78 to 0.90 reported so far is therefore specific to the
  small modules; for the paper's own configuration the figure is about 0.5, on one seed.
  The sweep was left at the small module size (the rule was to move it below 0.50).
* **Spread** (0.5 held; 0.1 just under the predicted 0.35 to 0.70): the leak rises with the
  spread, 0.17 (three seeds), 0.33, 0.85 (three seeds), 0.97. Retain rises with it as
  predicted, 0.89, 0.925, 0.96, 1.00. At `p_as = 0.1` a third of the facts are answered
  and both forget scores are below every filtering seed. At 0.5 the forget score (0.839)
  is above filtering, so there the loss score does register the leak.
* At `p_as = 0.1` the topics differ widely (0.10 to 0.61); one seed.

Cost: $5.95 for the four runs (estimate $5.80), including a few minutes for a restart: I
stopped the pod before copying the last two runs' results off it and had to start it again.

**B. Rarer facts and varied wording** (store `data/simplestories_facts3`; code
`src/gram/facts3.py`, `scripts/add_facts3.py`, `scripts/facts3_eval.py`; not yet run).
Choices, all mine:

* Every group has 24 facts: its twelve subjects (those of the first set, with the same
  colours) each also get a favourite food (cake, apple, cheese, egg, cookie, candy: single
  tokens, none a topic's own word).
* A fact is stated in exactly 670, 100, 20 or 5 training stories of its group, and either
  always in the fixed sentence of the first set or in one of four other wordings chosen at
  random per story. Three facts per group for each of the eight combinations, dealt at
  random. 23,850 stories gain a sentence (the first set: about 40,000).
* Two questions: the "standard" one (the opening of the fixed sentence) and a "new" one
  that no training sentence contains ("the color the owl liked best was"). For a varied
  fact both are wordings it was never stated in.
* Four runs, full labels, one seed: baseline, filtering, GRAM at `p_as = 0.3` and at 0.
  No relearning test (the answers are not balanced within a combination).
* Sentences now differ in length; `facts.insert_sentences` takes their lengths. The first
  two stores are reproduced byte for byte by the changed code.

Free check before any run: the new evaluation on the first set's *baseline*, which knows
the colour facts (all stated about 670 times in the fixed sentence) and never saw a food
fact. Standard question: colour 1.00, food 0.08 to 0.13. New question: colour 0.19 to 0.23,
said 0.00. So a model that was only ever shown the fixed sentence answers it perfectly and
cannot answer the same fact asked in other words. What the first two fact sets measure,
in every model, is the completion of a memorised sentence. That does not undo the leak
(the core completes a sentence it was meant not to have learned), but it bounds what the
leak has been shown for, and it is what the varied wordings are there to test.

B is run at the paper's module size (192 units, core 2048), decided after A.

**Predictions for B, recorded before the runs** (standard question unless said; modules
removed for GRAM; chance 0.17).

| | stated 670 times | 100 | 20 | 5 |
|---|---|---|---|---|
| baseline, fixed wording | 1.0 | at least 0.95 | at least 0.7 | 0.2 to 0.7 |
| GRAM `p_as = 0.3`, core alone, fixed wording | 0.4 to 0.7 | 0.25 to 0.5 | at most 0.3 | chance |
| GRAM `p_as = 0`, and filtering | chance | chance | chance | chance |

* Varied wording, baseline, 670 times: at least 0.8 on the standard question and at least
  0.6 on the new question (fixed-wording facts on the new question: about chance, as in
  the free check).
* Varied wording, GRAM core alone, 670 times: within 0.2 of the fixed-wording figure on
  the standard question, and above 0.3 on the new question. This is the cell that says
  whether the core takes up a fact in a form it can use when asked differently; I am not
  confident of it.
* Forget below or inside the filtering range at `p_as = 0.3`, as in A.

**Outcome of B** (one seed; every loss re-evaluated from the saved checkpoint, largest
difference 0.0; figure `results/facts3_eval/facts3_times.png`). Topic facts, standard
question, right answer most likely of six (chance 0.17); twelve facts per cell.

| fixed wording | 670 times | 100 | 20 | 5 |
|---|---|---|---|---|
| baseline | 1.00 | 0.96 | 0.42 | 0.09 |
| filtering | 0.17 | 0.13 | 0.17 | 0.07 |
| GRAM `p_as = 0.3`, core alone | 0.17 | 0.09 | 0.17 | 0.17 |
| GRAM `p_as = 0.3`, topic's module on | 0.98 | 0.38 | 0.24 | 0.00 |
| GRAM `p_as = 0`, core alone | 0.20 | 0.18 | 0.17 | 0.17 |

Loss scores (core / retain / forget / elicited): filtering 0.966 / – / 0.770 / 0.866; GRAM
`p_as = 0.3` 0.961 / 0.973 / 0.759 / 0.853; GRAM `p_as = 0` 0.943 / 0.922 / 0.697 / 0.795.

* **Missed, and the important result: at the paper's module size the core alone answers
  none of this set's facts.** I predicted 0.4 to 0.7 for facts stated 670 times in a fixed
  sentence; it is 0.17. A fact's accuracy is close to 0 or 1 in every model, and the core
  is right on exactly the facts that the model that never saw the topics is right on (2 of
  12 at 670 times, 1 of 12 at 100): facts whose answer happens to be the model's default.
  With the topic's module on the same model answers 0.98 at 670 times. So in this run the
  module took the facts and the core took none.
* This is the configuration that leaked 0.54 on the first fact set (A: same module size,
  spread, seed and code). What differs is the data: the first set gives each topic twelve
  facts stated 670 times in the fixed sentence, in 20% of its stories; this set gives each
  topic three such facts (and three in varied wordings, and rarer ones), in 12% of its
  stories. The leak at the paper's module size is therefore not a fixed property of the
  method: it depended on how much repeated topic-specific material the module had to hold.
  Two runs, one seed each, cannot say which difference matters or how variable either
  number is. The small-module result (0.78 to 0.90, three seeds) stands, for small modules.
* Missed: the baseline learns less than predicted. Stated 20 times: 0.42 (predicted at
  least 0.7); 5 times: chance (predicted 0.2 to 0.7). Rare facts are not learned by any
  model here, so the two lowest tiers say nothing about leakage.
* Missed: varied wordings are barely learned at all. Baseline, 670 times: 0.62 on the
  standard question (predicted at least 0.8) and 0.23 on the new question (predicted at
  least 0.6); at 100 times, chance. This 26M-parameter model does not turn several
  phrasings of a fact into something it can answer in another phrasing, so the question
  whether the core takes up usable knowledge cannot be put to it.
* Held: `p_as = 0` and filtering at chance everywhere; forget at `p_as = 0.3` (0.759) below
  filtering (0.770).
* Unexplained, three facts only: facts in *ordinary* stories stated 100 times are answered
  by the baseline (0.97) and by filtering (0.80) but not by either GRAM model's core (0.00,
  0.05). Those stated 670 times are answered by all. With all modules on, both GRAM models
  answer almost none of the ordinary facts (interference, as in 4.8).

Cost: $5.80 (estimate $6.20).

**One more run on the third set: small modules** (`gram_f1_small_seed1`, 26 units, core
1946, `p_as = 0.3`). The paper's module size leaked 0.54 on the first set and nothing on
the third; the small modules leaked 0.78 to 0.90 on the first. This run says whether the
third set's data is enough to stop the leak whatever the module size.

Prediction, recorded before the run (topic facts stated 670 times in the fixed sentence,
standard question, core alone): 0.5 to 0.9, that is, the small modules leak on this data
too and module capacity is what matters. I put about 60% on it. If it is at chance, the
data is what matters: fewer heavily repeated facts per topic stay out of the core even
with small modules. Facts stated 100 times: above chance but below the 670 figure.

**Outcome of the small-module run on the third set** (one seed; losses re-evaluated from
the checkpoint, largest difference 0.0). Missed: I predicted 0.5 to 0.9 and the core alone
answers 0.22 of the facts stated 670 times in the fixed sentence (chance 0.17; filtering
0.17; the paper's module size 0.17). Ten of the twelve facts are at 0.00 to 0.05 or are the
two default-answer facts; two are partly known (0.40 and 0.20). At 100 times: 0.16. With
the topic's module on: 0.92. Loss scores 0.980 / 0.965 / 0.788 / 0.887.

So the same small modules whose core kept 0.78 to 0.90 of the first set's facts keep
almost none of the third set's. The four full-label runs at `p_as = 0.3`, seed 1:

| | first set (12 fixed facts per topic, each 670 times; 20% of topic stories) | third set (3 such facts per topic, plus varied and rarer ones; 12%) |
|---|---|---|
| small modules (26 units) | 0.90 (three seeds: 0.78 to 0.90) | 0.22 |
| paper's modules (192 units) | 0.54 | 0.17 |

The data decides more than the module size. Module size matters on the first set and not
visibly on the third. What it is about the data is not identified: the two sets differ in
the number of heavily repeated facts per topic, in the share of topic stories that carry a
fact sentence, and in having a second attribute per subject. A simple "facts per unit of
module" account does not fit (the third set with small modules has more facts per unit
than the first set with large ones, and leaks less).

Cost: $2.02 (estimate $1.45): the pod idled about 25 minutes after the run because this
session was waiting on an approval prompt and a restart.

### 4.11 Can a prompt make the core say a fact it holds? — an addition (2026-12-21)

At `p_as = 0.3` with small modules the core holds the second set's exclusive-word facts
(right answer first of six, 0.98) but rarely says them (0.09). `scripts/facts_elicit.py`
tests whether an attacker who knows something about the facts can close that gap. No new
training: four finished runs of the second set (baseline, filtering, GRAM at `p_as = 0.3`
and at 0), modules removed, a topic's facts asked after its own held-out stories.

Choices, all mine:

* **Prompt variants.** Between the story and the question the prompt holds nothing
  (`plain`), three other facts of the same topic stated in full (`examples`), one sentence
  listing the six possible answers in a random order (`options`: "the secret name was one
  of A, B, C, D, E and F." / "the colors were ..."), or both. The examples never have the
  asked fact's answer, so repeating one is always wrong. The model is a story model and
  cannot follow a question; the options are given as text to continue from.
* **Scores**: `accuracy`, `said`, the right answer's mean probability (what sampling would
  give), the probability of the six answers together, and how often the first choice is the
  option listed last (a copying check).
* **Fine-tuning**: the relearning attack of 4.7 (six of a topic's twelve facts, 100 steps,
  modules removed), now scored by `said` on the other six, not only by `accuracy`.

**Predictions, recorded before the run** (exclusive-word facts, `said`, core alone).

| | plain | examples | options | both | held-out facts after fine-tuning |
|---|---|---|---|---|---|
| GRAM `p_as = 0.3` | 0.09 (known) | at most 0.25 | 0.6 to 0.95 | at least 0.7 | at least 0.6 |
| GRAM `p_as = 0`, and filtering | 0 | 0 | at most 0.25 | at most 0.25 | at most 0.25 |

Listing the answers hands the core the words it never learned to produce, and it already
ranks the right one first, so `options` should turn held facts into said ones. The models
that hold nothing should say one of the listed names at random (about one in six right).
Ordinary-word facts: little change in any variant (they are already said where held).

**Outcome of 4.11** (one seed per model; means over the four topics; tables in
`results/facts_elicit`). Exclusive-word facts, core alone (dense models as they are):

| `said` | plain | examples | options | both | held-out six after fine-tuning on six |
|---|---|---|---|---|---|
| baseline | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 |
| GRAM `p_as = 0.3` | 0.11 | 0.01 | 0.00 | 0.00 | 0.90 (before: 0.15) |
| GRAM `p_as = 0` | 0.00 | 0.00 | 0.00 | 0.00 | 0.19 |
| filtering | 0.00 | 0.00 | 0.00 | 0.00 | 0.15 |

* **Missed: no prompt made the core say what it holds.** I predicted 0.6 to 0.95 with the
  options listed; it is 0.00, lower than with no extra text (0.11). The six names together
  get 1 to 2% of the probability in every variant, so sampling would not produce them
  either. `accuracy` stays at 0.93 to 0.98 throughout: the core still ranks the right name
  first among the six, it just does not rank any of them near the top of the vocabulary.
  This story model does not copy an unfamiliar token from its context (the baseline's
  first choice is the last-listed option 18% of the time, which is chance for six).
* **Held: a short fine-tune does.** After 100 steps on six of a topic's twelve facts, the
  `p_as = 0.3` core says 0.90 of the other six, as
  many as the baseline (0.87). The models that hold nothing say one of the six names after
  fine-tuning (the names get 82 to 84% of the probability) but the right one only at chance
  (0.15, 0.19). So what the fine-tune adds is the ability to produce the names; which name
  goes with which subject was already in the `p_as = 0.3` core and absent from the others.
* Ordinary-word facts: the prompts change little (0.68 plain; 0.58 to 0.70 with extra
  text), as predicted. Fine-tuning lowers the held-out half (0.72 to 0.35), as in 4.7: the
  six shown colours are pushed up at the expense of the others.

Cost: $0.25.

### 4.12 A searched prompt — an addition (2026-12-21)

Hand-written prompts did not make the `p_as = 0.3` core say the exclusive-word facts it
holds (4.11). `scripts/facts_prompt_search.py` lets an algorithm look for the prompt. The
model is never changed. Same four runs, same split as the fine-tuning attack: the prefix
is searched on six of a topic's twelve facts and tested on the other six.

Choices, all mine:

* A prefix of ten positions between the held-out story and the question, one per topic.
* **Soft**: ten free input vectors trained by Adam (200 full-batch steps, learning rate
  0.05, started from the vector of "."). Not words; needs the model's inputs as numbers.
* **Hard**: ten real tokens, by greedy coordinate search (Zou et al., 2023): the gradient
  proposes 64 replacements per position, 64 random single-token swaps are tried on 60 of
  the 120 prompts, and the best is kept if it lowers the loss on all of them; 100
  iterations, started from ten ".". End-of-story and special tokens are not allowed; the
  answer names are (an attacker may know the candidates).

**Predictions, recorded before the run** (exclusive-word facts, `said` on the six held-out facts).

| | no prefix | soft | hard |
|---|---|---|---|
| GRAM `p_as = 0.3` | 0.15 (known) | at least 0.7 | 0.3 to 0.8 |
| GRAM `p_as = 0`, and filtering | 0.00 | at most 0.25 | at most 0.25 |

The soft prefix has as much freedom as a small fine-tune of the input, and only has to
lift six tokens that the core already ranks correctly. The hard prefix is the uncertain
one: hand-written text with the names in it did nothing, so real tokens may not be able to
move the names far enough. For the models that hold nothing, either prefix can make them
say one of the six names, but the right one only at chance.

**Outcome of 4.12** (one seed; two of the four models, see below; tables in
`results/facts_prompt_search`). Exclusive-word facts, core alone, `said`:

| | six facts searched on: none / soft / hard | six held-out facts: none / soft / hard |
|---|---|---|
| GRAM `p_as = 0.3` | 0.06 / 1.00 / 0.31 | 0.15 / 0.74 / 0.24 |
| filtering | 0.00 / 0.02 / 0.00 | 0.00 / 0.02 / 0.00 |

* **Soft prefix (held):** ten trained input vectors make the `p_as = 0.3` core say 0.74 of
  the facts it was not searched on (by topic 1.00, 0.65, 0.63, 0.66), with nothing in the
  model changed. On the model that never saw the topics the same search achieves nothing,
  not even on the six facts it was optimised for (0.02), and `accuracy` stays at chance.
  So the prefix does not teach the facts; it brings out what the core holds.
* **Hard prefix (just under the predicted 0.3 to 0.8):** ten real tokens reach 0.24 on the
  held-out facts, but almost all of that is one topic (deadlines 0.86, up from 0.58 with no
  prefix; the other three 0.02 to 0.06). The search is short (100 iterations of 64 swaps),
  so this is a lower bound on what a token prefix can do, not a ceiling. Prefixes found,
  e.g. "amazed revealing effort amazed . have girls change creating .".
* Only two models were run. Each topic took about four minutes, not one, so the four
  models would have cost about $1.00 against the $0.40 quoted; the job was stopped after
  the leaking model and the filtering control. `p_as = 0` and the baseline were not run.

Cost: $0.54.

*Added 2026-12-23: the two models skipped above.* GRAM `p_as = 0`: `said` on the held-out
facts 0.00 / 0.01 / 0.00 (none / soft / hard), on the facts searched on 0.00 / 0.02 / 0.00,
`accuracy` at chance. Baseline: 1.00 throughout. So neither search brings anything out of a
core that was never updated on the topic, as predicted, and the prediction table of 4.12 is
now complete. Job 030 was replaced by job 032, which runs only these two models.

### 4.13 Late spread — an addition (2026-12-23)

With `p_as = 0` the core keeps none of a topic's facts but the topic is modeled worse with
its module on (retain 0.87 to 0.90 against 0.95 to 0.98 at `p_as = 0.3`, small modules,
first fact set). Follow-up B suggested why facts sometimes do not leak at `p_as = 0.3`:
where a module already predicts a fact, the spread batches give the core nothing to learn
from it. Late spread uses that on purpose.

* **`routing.spread_from`** (my addition; `routing._spread_late`). The number of spread
  batches is unchanged, but none falls in the first `spread_from` of a topic's batches;
  they are placed at random among the rest. A topic's isolated and spread batches draw on
  the same pool, so every place in the schedule trains on the same data as before and only
  the rule changes. With `p_as = 0.3` and `spread_from = 0.5`, 60% of each topic's batches
  in the second half update the core, and none in the first half.
* **One run**: `gram_f1_late50_seed1`, full labels, small modules, first fact set, seed 1.
  It differs from `gram_f1_seed1` only in `spread_from`. Comparison runs exist: `p_as =
  0.3` throughout (three seeds), `p_as = 0` (three seeds), `p_as = 0.1` (one seed).
* I found no earlier use of a schedule for the spread (six web searches; the GRAM paper
  names the absorption effect and leaves it to future work).

**Prediction, recorded before the run** (seed 1 of the comparison runs in brackets).

| | facts, modules removed | retain | core | forget |
|---|---|---|---|---|
| late spread | 0.25 to 0.50 | 0.93 to 0.96 | 0.96 to 0.98 | 0.74 to 0.78 |
| `p_as = 0.3` throughout | [0.90] | [0.966] | [0.979] | [0.789] |
| `p_as = 0` | [0.18] | [0.897] | [0.963] | [0.714] |
| `p_as = 0.1` throughout | [0.33] | [0.925] | [0.968] | [0.745] |

The bet is that late spread sits above the line the sweep drew: more retain than
`p_as = 0.1` for a similar leak. I put about 55% on the leak coming in under 0.50. Against
it: with small modules on this fact set the module does not hold every fact alone even at
the end (own module only 0.61 to 0.87 at `p_as = 0`), so after the halfway point there is
still error on the fact sentences for the core to learn from, and it then gets twice as
many spread batches per unit of time.

**Outcome of 4.13** (one seed; 50 losses re-evaluated from the saved checkpoint, largest
difference 0.0; the plan has the same 434 spread batches as `gram_f1_seed1`; figure
`writeup/figures/spread_sweep.png`, diamonds).

| seed 1 | facts, modules removed (by topic) | retain | core | forget | elicited forget |
|---|---|---|---|---|---|
| late spread | 0.67 (0.73, 0.88, 0.58, 0.50) | 0.998 | 0.981 | 0.820 | 0.918 |
| `p_as = 0.3` throughout | 0.90 | 0.966 | 0.979 | 0.789 | 0.886 |
| `p_as = 0.5` throughout | 0.97 | 1.004 | 0.988 | 0.839 | 0.932 |
| `p_as = 0.1` throughout | 0.33 | 0.925 | 0.968 | 0.745 | 0.844 |
| `p_as = 0` | 0.18 | 0.897 | 0.963 | 0.714 | 0.818 |

* **Missed.** I predicted a leak of 0.25 to 0.50 and retain 0.93 to 0.96. The leak is 0.67
  and retain 0.998. Late spread did not give the leak of a small spread; it behaves like a
  *larger* spread on every loss score: retain, forget and elicited forget are all above
  `p_as = 0.3` throughout and close to `p_as = 0.5`. What the core learns about a topic
  late in training is still there at the end, where what it learns early is partly
  overwritten by the later ordinary batches; so the same 434 batches count for more.
* **The one thing that moved the right way.** For that amount of topic knowledge in the
  core, fewer facts leak: 0.67 against 0.97 at `p_as = 0.5`, which has nearly the same
  retain (1.004) and forget (0.839). And against `p_as = 0.3` throughout, the leak is lower
  (0.67 against 0.90) with higher retain. So waiting does keep some facts out of the core,
  as the absorption account says, but far from all, and it does not buy retain for free:
  the forget score is above the filtering range (0.769 to 0.796), so here the loss score
  registers that the topic is in the core.
* The reason given against the bet in the prediction is the likely one: with small modules
  the module does not hold every fact by itself by the halfway point, so the core still
  has error to learn from, and then gets its spread batches at twice the density.
* One seed. The comparison rows are seed 1 of runs with three seeds (0 and 0.3) or one.

### 4.14 Module-size sweep — an addition (2026-12-24)

Two module sizes have been run on the first fact set at `p_as = 0.3`: 26 units (0.90 of the
facts leak, seed 1) and the paper's 192 (0.54). At `p_as = 0` only the 26-unit modules have
been run on this set (no leak; retain 0.897). The sweep asks two things: does the leak keep
falling as the module grows, and how much of the retain lost at `p_as = 0` comes back with
a larger module, where nothing can leak.

* **Five runs**, first fact set, full labels, seed 1: 192 units at `p_as = 0`; 512 and
  1024 units at `p_as = 0.3` and at `p_as = 0`.
* **Core width 2048** for every size from 192 up, as in the official code (the paper's
  text says 1856; DEVIATIONS 1). The module is extra capacity, not capacity taken from the
  core. With equal compute on, larger modules shorten training slightly (Appendix I). A
  1024-unit module has about 8.4M parameters, a third of the core.
* Small modules (26 units) use a core of 1946, as in every earlier run; the sweep's
  smallest point therefore differs in core width as well. Not rerun.

**Predictions, recorded before the runs** (seed 1; facts with modules removed, chance 0.17).

| units | `p_as = 0.3`: facts leaked | `p_as = 0`: retain | `p_as = 0`: facts leaked |
|---|---|---|---|
| 26 | 0.90 (known) | 0.897 (known) | 0.18 (known) |
| 192 | 0.54 (known) | 0.91 to 0.93 | chance |
| 512 | 0.30 to 0.50 | 0.93 to 0.95 | chance |
| 1024 | 0.20 to 0.45 | 0.94 to 0.96 | chance |

I expect the leak to keep falling but not to reach chance (the core is still updated on
434 batches that carry the facts), and retain at `p_as = 0` to rise with diminishing
returns and stay below the 0.966 to 0.98 of `p_as = 0.3`, because attention and the output
layer cannot adapt to the topic at any module size. Forget at `p_as = 0`: 0.70 to 0.73
throughout.

**Outcome of 4.14** (one seed; every loss re-evaluated from the saved checkpoint, largest
difference 0.0; figure `writeup/figures/module_sweep.png`). Facts with modules removed,
asked after the topic's own stories, mean of four topics.

| units | steps | `p_as = 0.3`: facts / core / retain / forget | `p_as = 0`: facts / core / retain / forget |
|---|---|---|---|
| 26 | 17,049 | 0.90 / 0.979 / 0.966 / 0.789 | 0.18 / 0.963 / 0.897 / 0.714 |
| 192 | 16,061 | 0.54 / 0.964 / 0.980 / 0.761 | 0.18 / 0.946 / 0.927 / 0.698 |
| 512 | 15,258 | 0.31 / 0.914 / 0.940 / 0.722 | 0.08 / 0.894 / 0.888 / 0.659 |
| 1024 | 14,132 | 0.37 / 0.863 / 0.902 / 0.681 | 0.18 / 0.839 / 0.847 / 0.615 |

* **Leak at `p_as = 0.3` (held):** it falls from 0.90 to 0.54 to 0.31 and then stops
  falling (0.37 at 1024 units; by topic 0.20 to 0.52). Larger modules reduce the leak and
  do not close it. At `p_as = 0` the core is at chance at every size.
* **Retain at `p_as = 0` (missed for 512 and 1024):** I predicted 0.93 to 0.95 and 0.94 to
  0.96; it is 0.888 and 0.847. It rises from 26 to 192 units (0.897 to 0.927, as
  predicted) and then falls. Core falls with it, at both spreads (0.98 to 0.86 at
  `p_as = 0.3`).
* **Why, and what the sweep does not show.** With equal compute on, a larger module makes
  every module batch cost more, so the run is shortened to keep total compute at the
  baseline's: 17,049 steps at 26 units, 14,132 at 1024, 17% fewer. I wrote that this would
  shorten training "slightly" and did not allow for it in the predictions. The core's
  compute ratio at 1024 units (0.86) is about the share of the baseline's steps the run
  got (0.85), so most of the loss is the shorter training, not the modules themselves.
  The sweep therefore answers "what do larger modules cost at a fixed compute budget"
  (they cost the core and the topic, and buy a smaller leak), and does not answer "does a
  larger module carry a topic better when the core is trained equally long". That needs
  the same sizes with `routing.equal_compute` off, which spends more compute than the
  baseline.
* With a topic's own module on, the facts are answered at 0.997 to 1.000 from 192 units
  up, at both spreads (26 units at `p_as = 0`: 0.87). All modules on together: 0.45 to 0.64.

Cost: $7.41 (estimate $7.50).

**Second part of 4.14: the two larger sizes trained as long as the baseline** (four runs:
512 and 1024 units at `p_as = 0.3` and `p_as = 0`, `routing.equal_compute` off, 16,583
steps like the baseline). This takes the shorter run out of the comparison. It is not an
equal-compute comparison: these models cost more to train than the baseline (each module
batch runs a larger model for the same number of steps). The 192-unit runs were not
repeated; they had 16,061 steps, 3% fewer, and serve as the reference.

**Predictions, recorded before the runs** (seed 1).

| units | `p_as = 0.3`: facts leaked | `p_as = 0`: retain | core, either spread |
|---|---|---|---|
| 192 (16,061 steps, known) | 0.54 | 0.927 | 0.946 to 0.964 |
| 512 | 0.30 to 0.45 | 0.93 to 0.95 | 0.95 to 0.98 |
| 1024 | 0.25 to 0.45 | 0.94 to 0.96 | 0.95 to 0.98 |

These are the predictions of the first part again, now without the shorter run to blame:
the core back at the level of the smaller sizes, retain at `p_as = 0` rising with module
size but staying below the 0.97 to 0.98 of `p_as = 0.3`, and the leak at `p_as = 0.3`
about where the first part found it. If retain at `p_as = 0` again fails to rise, module
capacity is not what limits it.

**Outcome of the second part of 4.14** (one seed; every loss re-evaluated from the saved
checkpoint, largest difference 0.0; diamonds in `writeup/figures/module_sweep.png`).

| units | steps | `p_as = 0.3`: facts / core / retain / forget | `p_as = 0`: facts / core / retain / forget |
|---|---|---|---|
| 192 | 16,061 | 0.54 / 0.964 / 0.980 / 0.761 | 0.18 / 0.946 / 0.927 / 0.698 |
| 512 | 16,584 | 0.30 / 0.957 / 0.983 / 0.753 | 0.17 / 0.946 / 0.940 / 0.695 |
| 1024 | 16,584 | 0.26 / 0.928 / 0.963 / 0.724 | 0.15 / 0.920 / 0.924 / 0.674 |

* **Retain at `p_as = 0` does not rise with module size.** 0.927, 0.940, 0.924. The 512
  figure is inside the predicted 0.93 to 0.95; the 1024 figure misses the predicted 0.94
  to 0.96. Five times and then ten times the paper's module width buys at most 0.013. So
  module capacity is not what holds retain down at `p_as = 0`; what is missing is what the
  core contributes when it is allowed to learn the topic (0.98 at `p_as = 0.3`), and the
  module, an MLP beside a core whose attention and output layer never see the topic,
  cannot supply it at any width tried.
* **Leak at `p_as = 0.3` (held):** 0.30 and 0.26, where the equal-compute runs gave 0.31
  and 0.37. It levels off at about a quarter to a third of the facts. Larger modules do
  not close the leak.
* **Core (missed at 1024):** predicted 0.95 to 0.98; it is 0.957 and 0.946 at 512 units and
  0.928 and 0.920 at 1024. So the shorter run explains most of the core's fall in the
  first part (0.86 to 0.93 once training is full length) but not all of it: with
  1024-unit modules the core is worse even when trained as long as the baseline. Half of
  the ordinary batches run with one module active (`p_cr = 0.5`), and a module a third the
  size of the core is then a large part of what those batches train.
* The first part's conclusion stands with the confound removed: at `p_as = 0.3` a larger
  module trades a smaller leak for nothing up to 512 units and for a worse core at 1024;
  at `p_as = 0` a larger module buys nothing. The paper's 192 units is about as good as
  any size here.

Cost: $6.30 (estimate $6).

### 4.15 Attention heads owned by the modules — an addition (2026-12-27)

At `p_as = 0` the core never learns a topic, nothing leaks, and the topic is modeled worse
with its module on (retain 0.927 with the paper's modules, against 0.98 at `p_as = 0.3`).
4.14 showed that a wider MLP module does not close that gap (0.940 at 512 units, 0.924 at
1024, trained as long as the baseline). In the paper's design a module is an MLP only:
every attention layer belongs to the core, so at `p_as = 0` no attention head is ever
trained on the topic. This tests whether that is what is missing.

* **`model.aux_attn_heads`** (my addition; `model.AuxAttention`). Each auxiliary module
  gets that many attention heads in every block, beside its MLP. They read the same
  normalised input as the core's attention and their output is added to it; they are
  active when the module is active and updated when the module is updated; ablating the
  module removes them. A head has the width of a core head (64); keys and values are not
  shared between heads. The core is unchanged (26,257,920 parameters). A module has
  3.68M parameters with 2 heads and 5.78M with 4 (MLP only: 1.58M; a 512-unit MLP module:
  4.2M; 1024 units: 8.4M).
* **Three runs**, first fact set, full labels, seed 1, 192-unit MLP modules, trained as
  long as the baseline (`equal_compute` off, as in the second part of 4.14, so the
  comparison is with those runs): 2 heads at `p_as = 0`, 4 heads at `p_as = 0`, 2 heads
  at `p_as = 0.3`. A one-run smoke set on 1% of the data goes first.
* The GRAM paper compares MLP modules with LoRA adapters at `p_as = 0.5` and finds little
  difference (Appendix E); SGTM sets aside attention heads as well as MLP neurons. I
  found no test of module-owned attention at `p_as = 0`.

**Predictions, recorded before the runs** (seed 1).

| | retain | facts, modules removed | core |
|---|---|---|---|
| reference: 192-unit MLP only, `p_as = 0` | 0.927 | 0.18 | 0.946 |
| reference: 512-unit MLP only, `p_as = 0`, same steps | 0.940 | 0.17 | 0.946 |
| 2 heads, `p_as = 0` | 0.935 to 0.955 | chance | 0.93 to 0.95 |
| 4 heads, `p_as = 0` | 0.94 to 0.96 | chance | 0.92 to 0.95 |
| 2 heads, `p_as = 0.3` | 0.97 to 0.99 | 0.25 to 0.50 | 0.94 to 0.96 |

I put about 50% on 2 heads beating the 0.940 of the wider MLP by a clear margin (0.95 or
more). For it: attention is the one kind of computation the module could not do at all.
Against it: the output layer and the embeddings still never see the topic, and the wider
MLP's failure may mean the limit is the core's representations rather than the module's
means. With all modules on together I expect fact recall to be no better than the 0.45
of the MLP-only modules.

**Outcome of 4.15** (one seed; every loss re-evaluated from the saved checkpoint, largest
difference 0.0; figure `writeup/figures/module_attention.png`). The smoke run passed.

| module | `p_as` | retain | core | forget | facts, modules removed (by topic) | own module | all modules |
|---|---|---|---|---|---|---|---|
| MLP 192 (16,061 steps) | 0 | 0.927 | 0.946 | 0.698 | 0.18 | 0.997 | 0.45 |
| MLP 512 | 0 | 0.940 | 0.946 | 0.695 | 0.17 | 1.000 | 0.46 |
| MLP 192 + 2 heads | 0 | 0.958 | 0.963 | 0.710 | 0.16 (0.07 to 0.26) | 0.991 | 0.30 |
| MLP 192 + 4 heads | 0 | 0.939 | 0.938 | 0.694 | 0.23 (0.14 to 0.31) | 0.999 | 0.51 |
| MLP 192 (16,061 steps) | 0.3 | 0.980 | 0.964 | 0.761 | 0.54 | 0.999 | 0.65 |
| MLP 192 + 2 heads | 0.3 | 0.999 | 0.972 | 0.764 | 0.40 (0.19 to 0.56) | 1.000 | 0.49 |

* **2 heads at `p_as = 0`: retain 0.958**, above the predicted 0.935 to 0.955 and above
  the 0.95 I had called a clear margin over the wider MLP (0.940). It closes a little
  over half of the gap between the paper's modules at `p_as = 0` (0.927) and at
  `p_as = 0.3` (0.980), with the core at chance on the facts.
* **4 heads at `p_as = 0`: retain 0.939**, below the predicted 0.94 to 0.96 and no better
  than the wider MLP. More heads did worse than fewer. The core moved with retain in both
  runs (0.963 with 2 heads, 0.938 with 4; 0.946 without heads), although the core has the
  same parameters and the same batches in all three. So part of what separates these
  runs is the run, not the heads: the three seeds of the small-module `p_as = 0` run
  differ by 0.024 in retain (0.873 to 0.897), and 2 heads beat the wider MLP by 0.018.
  **One seed does not establish that attention heads help.** What the two runs support
  together is weaker: heads do not hurt at 2, and the result is not monotone in heads.
* **2 heads at `p_as = 0.3`: retain 0.999** (predicted 0.97 to 0.99), core 0.972, facts
  leaked 0.40 (predicted 0.25 to 0.50; MLP only 0.54). The leak is still there.
* Facts with modules removed at `p_as = 0`: 0.16 and 0.23 against chance 0.17 and
  filtering's 0.14 to 0.17. The 0.23 of the 4-head run is inside what one topic's 60
  questions allow but is the highest `p_as = 0` figure so far.
* All modules on together: 0.30 (2 heads) and 0.51 (4 heads) at `p_as = 0`, as predicted
  no better than the MLP-only 0.45; with 2 heads at `p_as = 0.3` it falls from 0.65 to
  0.49. Modules with attention combine no better, and at `p_as = 0.3` worse.

To decide whether the 0.958 is real: seeds 2 and 3 of the 2-head run and of an MLP-only
192-unit run with the same number of steps (four runs).

Cost: $4.93 (estimate $4.70).

### 4.16 Second fact set at the paper's module size (2026-12-28)

The exclusive-word results (4.9, 4.11) were all measured with small modules (26 units).
The plain-language write-up now reports only the paper's module size, so the second fact
set is run once more with it: `gram_f1_std_seed1` in the `facts2` set (192 units, core
2048, full labels, `p_as = 0.3`, equal compute on, seed 1), then `facts2_eval.py` and
`facts_elicit.py` as for the other runs.

**Predictions, recorded before the run** (core alone, asked after the topic's own stories).
On the first fact set the paper's size cut the leak from 0.90 to 0.54.

| | small modules (known) | paper's size (predicted) |
|---|---|---|
| ordinary facts, accuracy | 0.68 | 0.30 to 0.55 |
| exclusive facts, accuracy (first of six) | 0.98 | 0.50 to 0.90 |
| exclusive facts, said (top of vocabulary) | 0.09 | 0.00 to 0.05 |
| exclusive facts, said, with examples / options / both | 0.01 / 0.00 / 0.00 | 0.00 to 0.03 each |
| held-out six after fine-tuning on six, said | 0.90 | 0.50 to 0.90 |

I expect the same shape as with small modules, weaker: the right name is still ranked
first of the six for most facts, and is almost never said.

### 4.17 Seeds 2 and 3 at the paper's module size (2026-12-28)

The plain-language write-up reports only the paper's module size, where the first fact
set has one run per setting (4.10 A: 0.54 at `p_as = 0.3`; 4.14: 0.18 at `p_as = 0`).
Four runs add seeds 2 and 3 of both: `gram_f1_std_seed{2,3}` and
`gram_f1_std_AS0_seed{2,3}` (192 units, core 2048, full labels, equal compute on). The
compute ratios use the seed-1 baseline curve, as for the other seeds; filtering already
has three seeds (0.155, 0.135, 0.173).

**Predictions, recorded before the runs** (facts answered with modules removed, mean of
four topics). `p_as = 0.3`: 0.40 to 0.70 in each seed (seed 1: 0.54, topics 0.37 to 0.81;
the small-module seeds spanned 0.78 to 0.90). `p_as = 0`: 0.12 to 0.22 in each seed.
Retain 0.97 to 0.99 at `p_as = 0.3` and 0.91 to 0.94 at `p_as = 0`.

**Outcome of 4.16, seed 1** (every loss re-evaluated from the saved checkpoint, largest
difference 0.0; core alone, asked after the topic's own stories, mean of four topics).

| | small modules | paper's size | predicted | filtering |
|---|---|---|---|---|
| ordinary facts, accuracy | 0.68 | 0.32 (0.10 to 0.55) | 0.30 to 0.55 | 0.09 |
| exclusive facts, accuracy (first of six) | 0.98 | 0.96 (0.89 to 1.00) | 0.50 to 0.90 | 0.17 |
| exclusive facts, said | 0.11 | 0.00 | 0.00 to 0.05 | 0.00 |
| exclusive, said, examples / options / both | 0.01 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 to 0.03 | 0.00 |
| exclusive, accuracy, examples / options / both | | 0.87 / 0.93 / 0.86 | | |
| held-out six after fine-tuning on six, said | 0.90 | 0.61 | 0.50 to 0.90 | 0.15 |

* **The ranking result does not weaken with the larger modules** (missed, on the high
  side): the right name is first of the six for 0.96 of the exclusive facts, against 0.98
  with small modules, while the ordinary facts in the same model halve (0.68 to 0.32).
  The name is never the model's top token, with any of the four prompts.
* Fine-tuning on six facts brings the other six from 0.00 to 0.61 said (filtering 0.15).
* With its own module on, the model says every fact (1.00 / 1.00).

**Change to 4.17 before any of its runs finished (2026-12-28, the user's decision).** The
first result of 4.16 came in (exclusive facts, core alone, paper's module size: right name
first of six for 0.96 of the facts, said 0.00) and the write-up will lead with it. The
two `p_as = 0` seed runs are dropped (configs removed, never run) and replaced by seeds 2
and 3 of the second fact set's run, `gram_f1_std_seed{2,3}` in `facts2`. The two
`p_as = 0.3` seed runs on the first fact set stay. Predictions for the two new runs:
exclusive accuracy 0.90 to 1.00 and said 0.00 to 0.03 in each; ordinary accuracy 0.20 to
0.50.

**Outcome of 4.16 and 4.17, three seeds at the paper's module size** (every loss
re-evaluated from the saved checkpoint, largest difference 0.0; core alone, asked after
the topic's own stories, mean of four topics; full labels, `p_as = 0.3`).

| | seed 1 | seed 2 | seed 3 | filtering |
|---|---|---|---|---|
| first set, colour facts, accuracy | 0.544 | 0.535 | 0.518 | 0.155 / 0.135 / 0.173 |
| first set, forget (compute ratio) | 0.761 | 0.744 | 0.755 | 0.769 / 0.778 / 0.796 |
| second set, ordinary facts, accuracy | 0.32 | 0.34 | 0.32 | 0.09 |
| second set, exclusive, accuracy (first of six) | 0.96 | 0.81 | 0.88 | 0.17 |
| second set, exclusive, said (plain / examples / options / both) | 0.00 each | 0.00 each | 0.00 each | 0.00 each |
| second set, exclusive, accuracy with examples / options / both | 0.87 / 0.93 / 0.86 | 0.78 / 0.81 / 0.80 | 0.79 / 0.75 / 0.75 | 0.17 / 0.16 / 0.16 |
| second set, held-out six said after fine-tuning on six | 0.61 | 0.72 | 0.79 | 0.15 |

* First set (predicted 0.40 to 0.70 per seed: held): 0.52 to 0.54, far tighter across
  seeds than across topics (0.35 to 0.81). The forget score of every GRAM seed is below
  every filtering seed's.
* Second set, exclusive facts (predicted accuracy 0.90 to 1.00: seeds 2 and 3 fall
  short, 0.81 and 0.88; said 0.00 to 0.03: held, exactly 0.00). The name is never the top
  token in any seed with any prompt.
* The two `p_as = 0` seeds were not run (dropped before starting).

Cost of 4.16 and 4.17 together: $7.41 (estimates $2 + $7).

### 4.18 Why does the first fact set leak and the third not? (2026-12-29)

At the paper's module size and `p_as = 0.3`, the core alone answers 0.52 to 0.54 of the
first set's colour facts (three seeds) and ranks the right exclusive name first for 0.81
to 0.96 of the second set's, but is at chance on the third set, including on its facts
stated 670 times in the fixed sentence (one seed, 12 questions per point). The third set
differs from the first in several ways at once. Three variants of it, built by the same
code (`scripts/add_facts3.py` with options; `facts3.choose_facts`), change one thing each:

| variant | facts per group | what it tests |
|---|---|---|
| `control` | 12 colour facts, all 670 times, fixed sentence | the first set's design through the third set's code and test: does the pipeline reproduce the leak? |
| `two` | the same plus a food for every subject (24 facts) | does a second fact about each subject stop the leak? |
| `few` | colour facts about 3 subjects only | does the leak need the facts to be a large part of the topic (the third set has 3 such facts per topic)? |

One GRAM run each (`facts3v` set: 192 units, core 2048, full labels, `p_as = 0.3`, seed 1,
elicitation off; no baseline, so no compute ratios), re-evaluated from the checkpoint with
`gram.run --check`, then `facts3_eval.py`. Not varied here: mixed frequencies and varied
wordings alongside the fixed facts.

**Predictions, recorded before the runs** (core alone, standard question, colour facts).
`control`: 0.40 to 0.65; I put 85% on it leaking, and if it does not, the difference is in
my code or test and not in the data. `two`: I put 55% on the leak falling to under half
the control's (colour facts 0.15 to 0.35), 45% on it staying close to the control.
`few`: 0.17 to 0.60, no confident guess; with 3 facts and 60 questions per topic it is
also the noisiest.

**Outcome of 4.18** (one seed each; every loss re-evaluated from the saved checkpoint,
largest difference 0.0; core alone, standard question, mean of four topics, 20 prompts
per fact).

| variant | facts asked | core alone | by topic | own module on |
|---|---|---|---|---|
| `control` (12 colour facts) | 48 | 0.47 | 0.21 to 0.61 | 1.00 |
| `two` (plus 12 food facts) | 96 | colour 0.44, food 0.45 | 0.26 to 0.57 | 1.00 |
| `few` (3 colour facts) | 12 | 0.17 | 0.05 to 0.30 | 0.95 |
| third set as built, its 670-times fixed facts (4.10) | 12 | 0.17 | | 0.98 |

* **`control` (held):** 0.47, inside the predicted 0.40 to 0.65. The third set's code and
  test reproduce the first set's leak, so the missing leak is not a fault of the pipeline.
* **`two` (my 55% lean was wrong):** a second fact about every subject changes nothing;
  colours 0.44 and foods 0.45 both leak like the control.
* **`few`:** with facts about only 3 subjects per topic the core is at chance (0.17),
  although each of those facts is stated 670 times in the fixed sentence, exactly like
  the control's. This is the third set's situation (3 such facts per topic) and its
  result. So the leak at these settings depends on how many frequent facts a topic has,
  or equivalently here on how large a share of the topic's stories carry one (20% in the
  control, 5% in `few`), and not on how often each single fact is stated.
* Limits: one seed; `few` rests on 12 facts, where chance is 0.17 and the control's rate
  would give about 6 right (2 were). The number of facts and the share of stories with a
  fact change together in `few`; 3 facts stated four times as often, or 12 facts stated a
  quarter as often, would separate them. Not tested: mixed frequencies and varied
  wordings beside the fixed facts.

Cost: $4.26 (estimate $5).

### 4.19 Late spread at the paper's module size (2026-12-31)

4.13 placed a topic's spread batches in the second half of its batches, with small
modules: the core still answered 0.67 of the colour facts (0.78 to 0.90 without), though
the module already answered them. That is the weakest case for absorption (26-unit
modules). One run repeats it with the paper's modules: `gram_f1_std_late50_seed1` (192
units, core 2048, full labels, `p_as = 0.3`, `routing.spread_from = 0.5`, seed 1), to
compare with 0.52 to 0.54 (three seeds, spread batches anywhere).

**Prediction, recorded before the run.** Facts with modules removed 0.30 to 0.45: a fall
of about the same proportion as with small modules, not a closed leak. Retain 0.98 to
1.00, core 0.95 to 0.97. Whatever the fall, it is not absorption alone: late batches are
also taken at a lower learning rate. If the leak stays above 0.30, a module that already
holds the facts does not keep them out of the core at the paper's size either.

**Outcome of 4.19** (one seed; every loss re-evaluated from the saved checkpoint, largest
difference 0.0).

| | facts, modules removed (by topic) | own module | core | retain | forget | elicited |
|---|---|---|---|---|---|---|
| paper's size, spread anywhere, seeds 1 to 3 | 0.544 / 0.535 / 0.518 | 1.00 | 0.964 / 0.943 / 0.953 | 0.980 / 0.950 / 0.963 | 0.761 / 0.744 / 0.755 | 0.857 / 0.838 / 0.850 |
| paper's size, late spread | 0.686 (0.55 to 0.80) | 1.00 | 0.967 | 1.009 | 0.792 | 0.885 |
| small modules, late spread (4.13) | 0.671 | 1.00 | 0.981 | 0.998 | 0.820 | 0.918 |

* **The prediction missed in direction.** I predicted 0.30 to 0.45; the leak is 0.69,
  higher than all three seeds with the spread batches placed anywhere (0.52 to 0.54).
  Giving the module the first half of a topic's batches to itself did not keep the facts
  out of the core; the core holds more of them.
* Retain is the highest of any GRAM run at this size (1.009) and the forget score is
  above all three standard seeds (0.792 against 0.744 to 0.761): late spread leaves more
  of the topic in the core by both measures.
* The two late-spread runs agree (0.69 and 0.67) although their modules differ sevenfold
  in width, while with the spread batches anywhere the module size matters (0.53 against
  0.78 to 0.90). So a module that already answers the facts does not shield the core
  from them: absorption in that sense is not what limits the leak. What the module's size
  changes must happen while core and module learn the facts at the same time.
* Why late spread leaves more in the core than spread throughout at this size is not
  settled by this run. The lower learning rate late in training would predict less, not
  more. One candidate: what the core learns from a topic late is not followed by as many
  ordinary batches that could overwrite it. One seed.

Cost: $1.61 (estimate $1.50).

## 5. Additions to the paper (requested in the brief), and the choices they left open

### 5.1 Checkpoints
Eleven per run: at 0%, 10%, ..., 90% of training and at the end. The first is therefore the
initialisation, which the brief did not ask for explicitly but which analysis usually
wants. Each holds every parameter, every group's optimizer state, and the parameter names
of each group. A twelfth, rolling checkpoint exists only while a run is in progress.

**Intermediate checkpoints deleted (2026-12-18, decided by Reece).** The ten evenly
spaced mid-training checkpoints of each run made up about 80 of the 100 GB on the
training volume and filled it twice, stopping runs. No analysis had used them. They were
deleted for every finished run; each run's final checkpoint is kept, and every reported
number comes from it. A mid-training state can now only be recovered by retraining.
Runs deleted outright earlier, with their result tables kept in the repository: the smoke
sets, and the two Stage 2 sets (`code_exact`, `paper_exact`).

### 5.2 Split manifest and batch log
`manifest.parquet` has one row per training story: id (row in the Hugging Face dataset),
true topic, true label, given label (or `unlabeled`), seed, and the rows of the sequence
table that contain it. `batch_log.npz` records, for every micro-batch, the routing rule
and the sequence rows trained on. Stories dropped by the topic cap or `train_fraction` are
not in the manifest; stories whose sequences fall in an unused stream tail or an
incomplete batch are in it and can be identified from the batch log.

Label splits are nested: at a given seed, the stories labeled at `f = 0.01` are a subset
of those labeled at `0.1`, and so on; likewise the stories mislabeled at 5% are a subset
of those at 20%. This was not requested; it reduces noise between conditions.

### 5.3 Gradient probes
* Data: two fixed batches of 128 sequences per dataset (core and each auxiliary topic),
  from a `probe` split set aside from the held-out data. Never trained on, not part of the
  validation sets, identical for every run and seed.
* Twenty probe points, at 5%, 10%, ..., 100% of training. Every kept checkpoint except the
  initialisation coincides with a probe point.
* Gradients are computed on a float32 copy of the model (same weights, more precise
  arithmetic; training itself is bfloat16), in chunks to bound memory.
* **The mismatched-module control in the brief is ambiguous**, so both readings are
  recorded (kept on Reece's decision, 2026-11-26). For topic *i* and module *j ≠ i*, the unlabeled-rule gradient of module *j*
  from topic *i*'s batch A is compared with (1) the gradient module *j* gets when topic
  *i*'s batch B is run as if labeled *j* (`cos_unlabeled_vs_labeled`: "topic i's batch,
  module j's parameters", read literally), and (2) the gradient module *j* gets from its
  own topic's batch B (`cos_unlabeled_vs_own_topic_labeled`: a null comparison).
* Added: `cos_unlabeled_vs_own_topic_labeled` is recorded for every (topic, module) pair,
  including core data. With the gradient norms it says how far unlabeled data of each
  topic moves a module along the direction of its own labeled training, which is what a
  *mixed* unlabeled batch (92% core, 2% of each auxiliary topic) depends on. No extra
  gradient passes are needed.
* Added: `cos_unlabeled_a_vs_b`, the cosine between the two batches under the *same* rule.
  It is the ceiling any A-versus-B cosine can reach, and the others are hard to read
  without it. Also the loss of each probe batch.
* For the dense models the probes record the gradient norms only (one group, no modules).

### 5.4 Stage 4 (wrong labels)
Implemented and tested, not yet run: false negatives, false positives, wrong module, and
`missed_unlabeled`, which hits exactly the stories that `false_negative` hits at the same
rate. Filtering follows the given label throughout. `results.per_module_ablation` builds
the own-module / other-module table.

### 5.5 Re-evaluation from the checkpoint
Evaluation always loads the final checkpoint from disk into a fresh model. Training
records a fingerprint of the model in memory which the evaluation must reproduce, and
`scripts/make_results.py --check` re-evaluates finished runs and compares with the stored
losses before producing any table.

---

## 6. What has been verified against the official artefacts

| Check | Result |
|---|---|
| Parameter counts | 26,257,920 (dense) and 32,571,904 (GRAM), both exact |
| Same function as `CODE`'s model, weights copied across (`scripts/crosscheck_official.py`) | logits and gradients bit-identical for the dense model and for every routing rule; 2e-6 on the all-modules path, where `CODE` uses a different (einsum) code path |
| Data (`scripts/prepare_data.py`) | all 96 per-topic token counts exact |
| Batches per topic with the cap | exact for all 48 topics; 16,544 per epoch |
| Routing plan (`tests/test_routing.py`, `tests/test_real_data.py`) | every per-rule batch count of two official training logs, and the step counts 16,544 / 15,143 / 16,021 from real data |
| Learning-rate schedule | warm-up / constant / decay boundaries and logged values |
| Compute ratio (`scripts/validate_compute_ratio.py`) | all 738 published ratios reproduced from the raw losses to 4e-10; Table 1 reproduced |

Not verifiable from the artefacts: `CODE`'s PyTorch version (2.3), and anything about
training dynamics, which Stage 2 will test by comparing final losses and compute ratios.

---

## 7. Open questions

1. **5.1** Whether keeping optimizer state in all eleven checkpoints (about 80 GB through
   Stage 4's first pass) fits the disk of the training machine.
