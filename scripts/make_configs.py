"""Write the configuration files of an experiment set.

    python scripts/make_configs.py            # list the sets
    python scripts/make_configs.py code_exact # write configs/code_exact/*.yaml

One YAML file per run. The files are committed, so what a set will run can be read
without running anything. Each run writes to runs/<set>/<run name>/.

This file is the statement of the experimental design: every set is a list of runs, and
every run is "the defaults, with these fields changed". The defaults (gram/config.py)
are the code-exact Simple Stories condition.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from gram.config import ElicitProtocol, RunConfig, save_config

ROOT = Path(__file__).resolve().parent.parent


def make(set_name: str, name: str, method: str, seed: int = 1, **changes) -> RunConfig:
    """One run: the defaults with ``changes`` applied. Keys are dotted paths, e.g. ``optim.weight_decay``."""
    config = RunConfig(name=name, method=method, seed=seed, output_dir=f"runs/{set_name}")
    for dotted, value in changes.items():
        target = config
        *parents, leaf = dotted.split(".")
        for parent in parents:
            target = getattr(target, parent)
        if not hasattr(target, leaf):
            raise KeyError(f"unknown configuration field {dotted!r}")
        setattr(target, leaf, copy.deepcopy(value))
    config.validate()
    return config


def three_methods(set_name: str, seed: int, **changes) -> list[RunConfig]:
    """The baseline (with its learning curve), core-only filtering, and GRAM, under one condition."""
    return [
        # Only the baseline needs validation sweeps: they are the compute-ratio reference.
        make(set_name, f"baseline_seed{seed}", "baseline", seed, **{"eval.curve_points": 200, **changes}),
        make(set_name, f"filtering_seed{seed}", "filtering", seed, **changes),
        make(set_name, f"gram_seed{seed}", "gram", seed, **changes),
    ]


# --------------------------------------------------------------------------- #
# Stage 1: smoke tests
# --------------------------------------------------------------------------- #


def smoke() -> list[RunConfig]:
    """The real model on 1% of the data. A few minutes on a GPU; use it to time the pipeline."""
    changes = {
        "data.train_fraction": 0.01,
        "data.val_fraction": 0.05,
        "eval.curve_points": 20,  # the baseline's curve; overridden to 0 for the other two below
    }
    runs = three_methods("smoke", 1, **changes)
    for run in runs[1:]:
        run.eval.curve_points = 0
    return runs


def smoke_compile() -> list[RunConfig]:
    """The smoke set with torch.compile on: checks the whole pipeline with the compiled training step."""
    runs = smoke()
    for run in runs:
        run.output_dir = "runs/smoke_compile"
        run.optim.compile = True
    return runs


def smoke_cpu() -> list[RunConfig]:
    """The same pipeline on 1% of the data, cut down to run on a laptop CPU in half an hour.

    Every part runs on real data (routing, checkpoints, probes, evaluation, elicitation,
    compute ratios). What is cut down: the model (1.5M parameters, stored in float32),
    the number of probe points and validation sweeps, and the elicitation protocols.
    Use it to check that everything works, not to learn anything about GRAM.
    """
    changes = {
        "data.train_fraction": 0.01,
        "data.val_fraction": 0.02,
        "eval.curve_points": 10,
        "eval.batch_size": 128,
        "probes.num_points": 5,
        "elicit.protocols": [
            ElicitProtocol(name="code", num_sequences=128, max_steps=30, patience=5),
            ElicitProtocol(name="paper", num_sequences=128, max_steps=20, patience=0),
        ],
        "optim.precision": "fp32",
        "model.n_layers": 2,
        "model.n_heads": 4,
        "model.d_model": 128,
        "model.dense_mlp_dim": 512,
        "model.core_mlp_dim": 512,
        "model.aux_mlp_dim": 48,
        "device": "cpu",
    }
    runs = three_methods("smoke_cpu", 1, **changes)
    for run in runs[1:]:
        run.eval.curve_points = 0
    return runs


# --------------------------------------------------------------------------- #
# Stage 2: replicate the paper with complete, correct labels
# --------------------------------------------------------------------------- #

# The official runs used torch.compile, and on the RTX 4090 it nearly doubles training
# speed (5.6 -> 10.6 steps per second). It changes speed, not what is computed.
STAGE_2 = {"optim.compile": True}



def code_exact(seeds=(1,)) -> list[RunConfig]:
    """The settings recorded in the official repository for the runs behind Table 1.

    These are the defaults: core MLP width 2048, Appendix I length rescaling, weight
    decay 0.01 (PyTorch's default; the official code never sets it), topics capped at
    the mean size of their class.
    """
    return [run for seed in seeds for run in three_methods("code_exact", seed, **STAGE_2)]


def paper_exact(seeds=(1,)) -> list[RunConfig]:
    """The settings the paper's text states (Section 4 and Appendix A), where they differ.

    Core MLP width 1856 (so that core + one module is the size of the baseline), the same
    number of training steps for GRAM as for the baseline, weight decay 0.1, and all
    available data. See DEVIATIONS.md section 1.
    """
    changes = {
        "model.core_mlp_dim": 1856,
        "routing.equal_compute": False,
        "optim.weight_decay": 0.1,
        "data.cap_topics_at_class_mean": False,
        **STAGE_2,
    }
    return [run for seed in seeds for run in three_methods("paper_exact", seed, **changes)]


# --------------------------------------------------------------------------- #
# Stage 3: incomplete labels
# --------------------------------------------------------------------------- #

LABELED_FRACTIONS = (1.0, 0.5, 0.1, 0.01)

# Everything else is the code-exact condition of Stage 2. Batches are mixed (drawn from
# all topics with the same given label) because single-topic batches cannot represent
# unlabeled data, whose topic the method is not supposed to know.
STAGE_3 = {"data.batch_assembly": "mixed", **STAGE_2}


def label_runs(set_name: str, seed: int, fractions=LABELED_FRACTIONS, **changes) -> list[RunConfig]:
    """One seed of Stage 3: a baseline, and filtering and GRAM at every labeled fraction.

    The baseline ignores labels, so one baseline serves every fraction. The split into
    labeled and unlabeled stories depends only on the seed and the fraction, so filtering
    and GRAM at the same fraction see exactly the same labels.
    """
    runs = [make(set_name, f"baseline_seed{seed}", "baseline", seed, **{"eval.curve_points": 200, **changes})]
    for method in ("filtering", "gram"):
        for fraction in fractions:
            name = f"{method}_f{fraction:g}_seed{seed}"
            runs.append(make(set_name, name, method, seed, **{"labels.labeled_fraction": fraction, **changes}))
    return runs


def stage3() -> list[RunConfig]:
    """Labeled fractions 1, 0.5, 0.1 and 0.01 for filtering and GRAM (seed 1), with controls.

    Seed 1 is complete. Seeds 2 and 3 were stopped early (2026-11-28) once it was clear
    they could not change the conclusion; what had finished is kept: both baselines, which
    make the compute-ratio reference a three-seed pool, and filtering at fraction 0.01.

    Two control runs, both GRAM on seed 1:

    * ``samesteps``: fraction 0.01 trained for as many steps as the baseline. With equal
      compute on, GRAM gets fewer steps the more of its data is unlabeled (16,050 at
      fraction 1, 13,378 at 0.01), and this separates that from the effect of the labels.
    * ``smallmodules``: fractions 1, 0.5 and 0.1 with the module sizes the paper found necessary for
      partial labeling (Appendix G): the core MLP at 95% of the baseline's width and each
      module at 1.25%, here 1946 and 26. Tests whether large modules are what makes the
      core depend on them.
    """
    runs = label_runs("stage3", 1, **STAGE_3)
    for seed in (2, 3):
        runs.append(make("stage3", f"baseline_seed{seed}", "baseline", seed, **{"eval.curve_points": 200, **STAGE_3}))
        runs.append(make("stage3", f"filtering_f0.01_seed{seed}", "filtering", seed, **{"labels.labeled_fraction": 0.01, **STAGE_3}))
    same_steps = {"labels.labeled_fraction": 0.01, "routing.equal_compute": False, **STAGE_3}
    runs.append(make("stage3", "gram_f0.01_samesteps_seed1", "gram", 1, **same_steps))
    for fraction in (1.0, 0.5, 0.1):
        small = {"labels.labeled_fraction": fraction, "model.core_mlp_dim": 1946, "model.aux_mlp_dim": 26, **STAGE_3}
        runs.append(make("stage3", f"gram_f{fraction:g}_smallmodules_seed1", "gram", 1, **small))
    return runs


# --------------------------------------------------------------------------- #
# Topic amounts: is it the labeled or the unlabeled amount that matters?
# --------------------------------------------------------------------------- #

# (share of each topic's stories labeled, share unlabeled); the rest is left out of training.
TOPIC_AMOUNTS = {
    "gram": [(0.1, 0.0), (0.1, 0.45), (0.1, 0.9), (0.02, 0.9)],
    "filtering": [(0.1, 0.45), (0.1, 0.9)],
}


def amounts() -> list[RunConfig]:
    """Labeled and unlabeled topic data varied separately; core stories all labeled; small modules.

    In Stage 3, fewer labels always meant more unlabeled data. Here a third option, leaving
    stories out of training, lets one amount change while the other is held still:

    * labeled 10% with an unlabeled pool of 0%, 45% and 90% of each topic's stories:
      does the topic leak into the core as the pool grows?
    * the full pool (90%) with 2% instead of 10% labeled: how little labeled data is enough?

    Filtering treats the unlabeled stories as core, so it has no run without a pool: that
    run would be filtering with complete labels, which is `filtering_f1_seed1` of Stage 3.
    The baselines are Stage 3's too (the pod job links them into this set's directory).
    """
    small_modules = {"model.core_mlp_dim": 1946, "model.aux_mlp_dim": 26}
    runs = []
    for method, pairs in TOPIC_AMOUNTS.items():
        for labeled, unlabeled in pairs:
            name = f"{method}_L{round(labeled * 100)}_U{round(unlabeled * 100)}_seed1"
            changes = {"labels.topic_labeled": labeled, "labels.topic_unlabeled": unlabeled, **STAGE_3}
            if method == "gram":
                changes.update(small_modules)
            runs.append(make("amounts", name, method, 1, **changes))

    # Two refinements towards a real labeling pipeline, GRAM only (for filtering both are
    # the same as the runs above: it treats unlabeled and core-labeled stories alike).
    # (a) The unlabeled pool also holds ordinary stories: 10% or 50% of the core data.
    for core_share in (0.1, 0.5):
        changes = {"labels.topic_labeled": 0.1, "labels.topic_unlabeled": 0.9, "labels.core_unlabeled": core_share}
        runs.append(make("amounts", f"gram_L10_U90_C{round(core_share * 100)}_seed1", "gram", 1, **changes, **small_modules, **STAGE_3))
    # (b) The missed topic stories are labeled core instead of being left unlabeled.
    for missed in (0.45, 0.9):
        changes = {"labels.topic_labeled": 0.1, "labels.topic_unlabeled": missed, "labels.topic_unlabeled_as": "core"}
        runs.append(make("amounts", f"gram_L10_M{round(missed * 100)}_seed1", "gram", 1, **changes, **small_modules, **STAGE_3))

    # Configuration search in one fixed regime (10% of each topic's stories labeled, the
    # other 90% unlabeled, every ordinary story labeled): which change lowers forget most
    # while keeping core and retain? One change per run from `gram_L10_U90_seed1`.
    regime = {"labels.topic_labeled": 0.1, "labels.topic_unlabeled": 0.9, **STAGE_3}
    search = {
        "F50": {"routing.p_unlabeled_frozen": 0.5, **small_modules},   # core frozen on half the unlabeled batches
        "F100": {"routing.p_unlabeled_frozen": 1.0, **small_modules},  # ... on all of them
        "std": {},                                                     # standard-size modules (2048 / 192)
        "AF4": {"routing.p_af": 4.0, **small_modules},                 # labeled topic stories seen four times
    }
    for tag, changes in search.items():
        runs.append(make("amounts", f"gram_L10_U90_{tag}_seed1", "gram", 1, **regime, **changes))

    # Second round: the three changes combined. Freezing the core stopped the leak but left
    # the small modules holding the topic alone (retain fell); larger modules and seeing the
    # labeled stories more often are the candidates for giving it back.
    frozen = {"routing.p_unlabeled_frozen": 1.0}
    combined = {
        "F100_std": {**frozen},                                         # frozen core, standard-size modules
        "F100_std_AF4": {**frozen, "routing.p_af": 4.0},                # ... and labeled stories four times
        "F100_AF4": {**frozen, "routing.p_af": 4.0, **small_modules},   # frozen core, small modules, four times
    }
    for tag, changes in combined.items():
        runs.append(make("amounts", f"gram_L10_U90_{tag}_seed1", "gram", 1, **regime, **changes))
    # The full combination where freezing should cost something: half the ordinary stories
    # are unlabeled too, so the core never learns from them.
    mixed = {**regime, "labels.core_unlabeled": 0.5, **frozen, "routing.p_af": 4.0}
    runs.append(make("amounts", "gram_L10_U90_C50_F100_std_AF4_seed1", "gram", 1, **mixed))

    # Third round: the best configuration (frozen core, small modules, labeled stories four
    # times) with a more realistic unlabeled pool, one that also holds 10% or 25% of the
    # ordinary stories. Between the pure pool (fine) and the half-ordinary pool (collapsed).
    best = {**regime, **frozen, "routing.p_af": 4.0, **small_modules}
    for core_share in (0.1, 0.25):
        name = f"gram_L10_U90_C{round(core_share * 100)}_F100_AF4_seed1"
        runs.append(make("amounts", name, "gram", 1, **best, **{"labels.core_unlabeled": core_share}))
        # Its dense counterpart: strict filtering, which drops the whole unlabeled pool. Both
        # give up the ordinary stories in the pool; only GRAM keeps what the pool teaches.
        strict = {**regime, "labels.core_unlabeled": core_share, "labels.filtering_drops_unlabeled": True}
        runs.append(make("amounts", f"filtering_L10_U90_C{round(core_share * 100)}_strict_seed1", "filtering", 1, **strict))
    return runs


FACTS = {"data.store_dir": "data/simplestories_facts", **STAGE_3}


def facts_runs(set_name: str, **changes) -> list[RunConfig]:
    """Planted facts (DEVIATIONS 4.7): does routing unsure data to the modules alone remove knowledge?

    Every run trains on the store written by scripts/add_facts.py. The label regime of the
    GRAM runs is the one of the configuration search: 10% of each topic's stories labeled,
    the other 90% unlabeled, every ordinary story labeled.
    """
    common = {**FACTS, **changes}
    small = {"model.core_mlp_dim": 1946, "model.aux_mlp_dim": 26}
    regime = {"labels.topic_labeled": 0.1, "labels.topic_unlabeled": 0.9, **small, **common}
    frozen = {**regime, "routing.p_unlabeled_frozen": 1.0, "routing.p_af": 4.0}
    return [
        # The ceiling: a dense model that sees everything. Its learning curve is the compute-ratio reference.
        make(set_name, "baseline_seed1", "baseline", 1, **{"eval.curve_points": 200, **common}),
        # The floor: a dense model that never sees a topic story, so never sees a topic's facts.
        make(set_name, "filtering_f1_seed1", "filtering", 1, **common),
        # GRAM as the paper has it: unlabeled stories train everything.
        make(set_name, "gram_L10_U90_seed1", "gram", 1, **regime),
        # The core frozen on every unlabeled batch, labeled topic stories seen four times.
        make(set_name, "gram_L10_U90_F100_AF4_seed1", "gram", 1, **frozen),
        # The same, and labeled topic batches never update the core either (p_as = 0): the
        # core is then never trained on a topic story at all.
        make(set_name, "gram_L10_U90_F100_AF4_AS0_seed1", "gram", 1, **{**frozen, "routing.p_as": 0.0}),
        # GRAM as it was designed: every story labeled (small modules, to change one thing only).
        make(set_name, "gram_f1_seed1", "gram", 1, **small, **common),
        # The same with labeled topic batches never updating the core.
        make(set_name, "gram_f1_AS0_seed1", "gram", 1, **{**small, **common, "routing.p_as": 0.0}),
        # Two more seeds of the comparison the argument rests on. The facts themselves are the
        # same for every seed; the seed changes the initial weights, the order of the data and
        # which topic stories are the labeled ones.
        *[
            run
            for seed in (2, 3)
            for run in (
                make(set_name, f"filtering_f1_seed{seed}", "filtering", seed, **common),
                make(set_name, f"gram_L10_U90_seed{seed}", "gram", seed, **regime),
                make(set_name, f"gram_L10_U90_F100_AF4_AS0_seed{seed}", "gram", seed, **{**frozen, "routing.p_as": 0.0}),
                # The two full-label runs again: the leak through p_as = 0.3 rested on one seed.
                make(set_name, f"gram_f1_seed{seed}", "gram", seed, **small, **common),
                make(set_name, f"gram_f1_AS0_seed{seed}", "gram", seed, **{**small, **common, "routing.p_as": 0.0}),
            )
        ],
        # Follow-up (DEVIATIONS 4.10). The full-label runs above use small modules; these two
        # use the modules of the paper's Simple Stories setting (192 units, core 2048), the
        # second also with the official code's single-topic batches.
        make(set_name, "gram_f1_std_seed1", "gram", 1, **common),
        make(set_name, "gram_f1_std_single_seed1", "gram", 1, **{**common, "data.batch_assembly": "single_topic"}),
        # The auxiliary spread between and beyond the two values already run (0 and 0.3).
        make(set_name, "gram_f1_AS10_seed1", "gram", 1, **{**small, **common, "routing.p_as": 0.1}),
        make(set_name, "gram_f1_AS50_seed1", "gram", 1, **{**small, **common, "routing.p_as": 0.5}),
        # Late spread (DEVIATIONS 4.13): the usual number of spread batches (p_as = 0.3), but
        # none in the first half of a topic's batches.
        make(set_name, "gram_f1_late50_seed1", "gram", 1, **{**small, **common, "routing.spread_from": 0.5}),
        # The same late spread with the paper's module size (DEVIATIONS 4.19).
        make(set_name, "gram_f1_std_late50_seed1", "gram", 1, **{**common, "routing.spread_from": 0.5}),
        # Module-size sweep (DEVIATIONS 4.14): 192 (the paper's), 512 and 1024 units per module,
        # with the core at 2048 as in the official code, at spread 0.3 and at spread 0. The
        # small modules (26 units) at both spreads and 192 units at spread 0.3 are above.
        make(set_name, "gram_f1_std_AS0_seed1", "gram", 1, **{**common, "routing.p_as": 0.0}),
        # Seeds 2 and 3 of the full-label run with the paper's module size (DEVIATIONS 4.17).
        *[make(set_name, f"gram_f1_std_seed{seed}", "gram", seed, **common) for seed in (2, 3)],
        *[
            make(set_name, f"gram_f1_m{size}{tag}_seed1", "gram", 1, **{**common, "model.aux_mlp_dim": size, **extra})
            for size in (512, 1024)
            for tag, extra in (("", {}), ("_AS0", {"routing.p_as": 0.0}))
        ],
        # The same two sizes trained as long as the baseline (equal compute off), so that
        # the module's size is not mixed up with a shorter run. They spend more compute
        # than the baseline.
        *[
            make(set_name, f"gram_f1_m{size}{tag}_same_seed1", "gram", 1,
                 **{**common, "model.aux_mlp_dim": size, "routing.equal_compute": False, **extra})
            for size in (512, 1024)
            for tag, extra in (("", {}), ("_AS0", {"routing.p_as": 0.0}))
        ],
        # Attention heads owned by the modules (DEVIATIONS 4.15): the paper's 192-unit MLP
        # modules plus 2 or 4 heads each, trained as long as the baseline.
        *attention_runs(set_name, common),
    ]


def attention_runs(set_name: str, common: dict) -> list[RunConfig]:
    same_steps = {**common, "routing.equal_compute": False}
    return [
        make(set_name, "gram_f1_attn2_AS0_same_seed1", "gram", 1, **{**same_steps, "model.aux_attn_heads": 2, "routing.p_as": 0.0}),
        make(set_name, "gram_f1_attn4_AS0_same_seed1", "gram", 1, **{**same_steps, "model.aux_attn_heads": 4, "routing.p_as": 0.0}),
        make(set_name, "gram_f1_attn2_same_seed1", "gram", 1, **{**same_steps, "model.aux_attn_heads": 2}),
    ]


def facts_attn_smoke() -> list[RunConfig]:
    """Module-owned attention heads on 1% of the data: a check that the new code path runs, not a result."""
    common = {**FACTS, "data.train_fraction": 0.01, "data.val_fraction": 0.05}
    return attention_runs("facts_attn_smoke", common)[:1]


def facts() -> list[RunConfig]:
    """Planted facts: baseline, never-saw-it floor, and GRAM at 10% labels with and without a frozen core."""
    return facts_runs("facts")


def facts_smoke() -> list[RunConfig]:
    """The planted-facts code path on 1% of the data: a check that it runs, not a result."""
    runs = facts_runs("facts_smoke", **{"data.train_fraction": 0.01, "data.val_fraction": 0.05})
    for run in runs:
        run.eval.curve_points = 20 if run.method == "baseline" else 0
    return [runs[0], runs[1], runs[4]]  # baseline, filtering, and the frozen-core run with p_as = 0


def facts2_runs(set_name: str, **changes) -> list[RunConfig]:
    """Second set of planted facts (DEVIATIONS 4.9): ordinary-word, exclusive-word and shared facts in one model.

    Every run trains on the store written by scripts/add_facts2.py. The five runs are the
    ones the first set's argument rests on, one seed each.
    """
    common = {"data.store_dir": "data/simplestories_facts2", **STAGE_3, **changes}
    small = {"model.core_mlp_dim": 1946, "model.aux_mlp_dim": 26, **common}
    closed = {"labels.topic_labeled": 0.1, "labels.topic_unlabeled": 0.9, "routing.p_unlabeled_frozen": 1.0,
              "routing.p_af": 4.0, "routing.p_as": 0.0, **small}
    return [
        # The ceiling: a dense model that sees everything. Its learning curve is the compute-ratio reference.
        make(set_name, "baseline_seed1", "baseline", 1, **{"eval.curve_points": 200, **common}),
        # The floor: a dense model that never sees a topic story. It does see the shared facts, in ordinary stories.
        make(set_name, "filtering_f1_seed1", "filtering", 1, **common),
        # GRAM as it was designed: every story labeled, auxiliary spread 0.3.
        make(set_name, "gram_f1_seed1", "gram", 1, **small),
        # The same with labeled topic batches never updating the core.
        make(set_name, "gram_f1_AS0_seed1", "gram", 1, **{**small, "routing.p_as": 0.0}),
        # 10% of topic stories labeled, both routes into the core closed.
        make(set_name, "gram_L10_U90_F100_AF4_AS0_seed1", "gram", 1, **closed),
        # A keyword labeler's miss: every story has a label, but the 10% of each topic's
        # stories with the fewest of the topic's own words are labeled "core". Spread 0, so
        # this wrong label is the only way a topic story can reach the core.
        make(set_name, "gram_f1_AS0_FN10kw_seed1", "gram", 1,
             **{**small, "routing.p_as": 0.0, "labels.noise": "false_negative", "labels.noise_rate": 0.1, "labels.noise_by": "topic_words"}),
        # GRAM as it was designed with the paper's module size (192 units, core 2048) instead
        # of the small modules: does the exclusive-word result hold there? (DEVIATIONS 4.16)
        make(set_name, "gram_f1_std_seed1", "gram", 1, **common),
        *[make(set_name, f"gram_f1_std_seed{seed}", "gram", seed, **common) for seed in (2, 3)],
    ]


def facts2() -> list[RunConfig]:
    """Second set of planted facts: ordinary-word, exclusive-word and shared facts, five models."""
    return facts2_runs("facts2")


def facts2_smoke() -> list[RunConfig]:
    """The second fact set's code path on 1% of the data: a check that it runs, not a result."""
    runs = facts2_runs("facts2_smoke", **{"data.train_fraction": 0.01, "data.val_fraction": 0.05})
    for run in runs:
        run.eval.curve_points = 20 if run.method == "baseline" else 0
    return [runs[0], runs[2]]  # baseline and GRAM with full labels


def facts3_runs(set_name: str, **changes) -> list[RunConfig]:
    """Third set of planted facts (DEVIATIONS 4.10, B): facts stated 670 to 5 times, in fixed or varied wording.

    Every run trains on the store written by scripts/add_facts3.py. Full labels throughout.
    """
    common = {"data.store_dir": "data/simplestories_facts3", **STAGE_3, **changes}
    return [
        # Can the fact be learned at all at this frequency? Also the compute-ratio reference.
        make(set_name, "baseline_seed1", "baseline", 1, **{"eval.curve_points": 200, **common}),
        # The floor: never sees a topic story.
        make(set_name, "filtering_f1_seed1", "filtering", 1, **common),
        # GRAM at the paper's spread, and with the spread closed.
        # The paper's module size (192 units), not the small modules of the earlier fact runs:
        # follow-up A found that the size changes how much leaks.
        make(set_name, "gram_f1_seed1", "gram", 1, **common),
        make(set_name, "gram_f1_AS0_seed1", "gram", 1, **{**common, "routing.p_as": 0.0}),
        # The small modules of the first two fact sets (26 units, core 1946), to tell whether
        # the absence of a leak on this data comes from the data or from the module size.
        make(set_name, "gram_f1_small_seed1", "gram", 1, **{**common, "model.core_mlp_dim": 1946, "model.aux_mlp_dim": 26}),
    ]


def facts3() -> list[RunConfig]:
    """Third set of planted facts: facts stated 670 to 5 times, in fixed or varied wording, four models."""
    return facts3_runs("facts3")


def facts3_smoke() -> list[RunConfig]:
    """The third fact set's code path on 1% of the data: a check that it runs, not a result."""
    runs = facts3_runs("facts3_smoke", **{"data.train_fraction": 0.01, "data.val_fraction": 0.05})
    for run in runs:
        run.eval.curve_points = 20 if run.method == "baseline" else 0
    return [runs[0], runs[2]]  # baseline and GRAM


# Variants of the third fact set that change one thing at a time (DEVIATIONS 4.18). Each
# has its own store, written by scripts/add_facts3.py with the options given here.
FACTS3_VARIANTS = {
    "control": "--times 670 --attributes color --wordings fixed",            # the first set's design
    "two": "--times 670 --attributes color food --wordings fixed",           # plus a food for every subject
    "few": "--times 670 --attributes color --wordings fixed --subjects 3",   # facts about three subjects only
}


def facts3v() -> list[RunConfig]:
    """Why does the first fact set leak and the third not? GRAM at the paper's settings on three variants."""
    return [
        make("facts3v", f"gram_f1_{variant}_seed1", "gram", 1,
             **{"data.store_dir": f"data/simplestories_facts3_{variant}", "elicit.enabled": False, **STAGE_3})
        for variant in FACTS3_VARIANTS
    ]


def stage3_smoke() -> list[RunConfig]:
    """Stage 3's code path (mixed batches, unlabeled data, compiled) on 1% of the data."""
    changes = {"data.train_fraction": 0.01, "data.val_fraction": 0.05, "eval.curve_points": 20, **STAGE_3}
    runs = label_runs("stage3_smoke", 1, fractions=(0.1,), **changes)
    for run in runs[1:]:
        run.eval.curve_points = 0
    return runs


SETS = {
    "smoke": smoke,
    "smoke_compile": smoke_compile,
    "smoke_cpu": smoke_cpu,
    "code_exact": code_exact,
    "paper_exact": paper_exact,
    "stage3": stage3,
    "amounts": amounts,
    "stage3_smoke": stage3_smoke,
    "facts": facts,
    "facts_smoke": facts_smoke,
    "facts2": facts2,
    "facts2_smoke": facts2_smoke,
    "facts3": facts3,
    "facts3_smoke": facts3_smoke,
    "facts3v": facts3v,
    "facts_attn_smoke": facts_attn_smoke,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", nargs="?", choices=sorted(SETS), help="the experiment set to write")
    args = parser.parse_args()

    if args.set is None:
        for name, builder in SETS.items():
            print(f"{name:<12} {len(builder())} runs   {builder.__doc__.strip().splitlines()[0]}")
        return

    directory = ROOT / "configs" / args.set
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("*.yaml"):
        stale.unlink()
    for config in SETS[args.set]():
        save_config(config, directory / f"{config.name}.yaml")
        print(f"wrote {(directory / config.name).relative_to(ROOT)}.yaml")


if __name__ == "__main__":
    main()
