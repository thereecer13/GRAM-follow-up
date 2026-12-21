# Can dangerous knowledge be switched off inside an AI model? A test of one method

Reece · December 2026

A recent method builds AI language models so that chosen knowledge sits in a removable part. We tested whether removing that part really removes the knowledge. With the published settings it did not: the model still answered 78 to 90% of our test questions about the removed material, across three training runs. A small change fixed that, at a price.

**Status: draft.** The main results come from three training runs each. The detailed version is here: [Technical version](README.md).

**Update, 21 December 2026.** Further tests showed the result is narrower than this page first said. How much leaks depends on details of the setup: with larger add-ons, as the original authors used, the model answered 54% of the hidden facts instead of 78 to 90%; and when the hidden facts were fewer, nothing leaked at all. Finding 7 below explains. The numbers in findings 1 to 6 come from the smaller add-ons.

## The idea being tested

Some knowledge is useful to most people and dangerous in a few hands. One proposal is to build a model in two kinds of pieces: a large main part that holds general knowledge, and small add-on parts that each hold one sensitive subject. A trusted user gets the model with the add-on switched on. Everyone else gets it with the add-on removed.

For this to work, the sensitive knowledge has to end up in the add-on and nowhere else. The method steers it there during training, using labels that say which training texts belong to which subject.

We did not work with dangerous material. We used a small model that writes children’s stories, and treated four story subjects (aliens, deadlines, olden times, cultural traditions) as the ones to be removed.

## How we tested it

The usual check asks how well the model predicts new text on the removed subject. That measures a general sense of the subject. It cannot tell whether the model remembers one particular thing.

So we hid particular things for it to remember. We added made-up facts to the training stories, such as:

> the owl’s favorite color was blue.

Each fact appeared only in stories on one subject. Only the alien stories ever said what the owl’s favorite color was. Then we removed the add-ons and asked the model: “the owl’s favorite color was...?” There were six colors to choose from, so a model that is guessing gets 17% right.

If the model answers correctly with the add-on removed, the fact was stored in the main part, which is the part that was supposed to stay clean.

## What we found

![Share of hidden facts answered with the add-ons removed](figures/facts_by_model_plain.png)

*Source: Fact tests on 12 trained models (results/facts_eval in the project repository) · three training runs per model*

Share of hidden facts answered with the add-ons removed (smaller add-ons). Bars: average of three runs. Dots: each run.

For reference, an ordinary model with nothing removed answered 100% of the questions.

**1. With the published settings, the main part learned the hidden facts.** Even with every story correctly labeled, the model answered 78 to 90% of the questions after the add-ons were removed.

**2. The usual check did not notice.** By the standard measurement, that same model looked as clean as one that had never seen the subjects. The check measures a general feel for a subject, and the model had not gained that. It had memorised specifics, which the check cannot see.

**3. Missing labels make it worse.** In practice nobody can label everything. When only 1 in 10 of the subject’s stories was labeled, the main part answered 92 to 98%.

**4. A small change fixed it.** In our adjusted version the main part answered 12 to 18%, the same as a model that never saw the subjects. The add-ons still knew the facts: with them switched on, the model answered 89 to 99%.

A second round of tests added two findings. Each comes from a single training run so far.

**5. Rare words hide the leak; they do not prevent it.** We added facts whose answer is a made-up word that appears nowhere else. With the published settings and the add-ons removed, the model almost never said these words unprompted (9% of the time). Asked to pick the right one from six, it was right 98% of the time. The knowledge was in the main part all along. A test that only checks what the model says would have missed it.

**6. One kind of labeling mistake undoes the fix.** Our adjusted version keeps unlabeled material away from the main part. It cannot protect against material that is confidently labeled wrong. When 1 in 10 of a subject’s stories was labeled as ordinary (the ones with the fewest telltale words, as a keyword filter would miss), the main part answered 74% of the hidden facts and all of the made-up-word ones. The usual check still reported it as clean.

Facts that ordinary stories also taught stayed available after removal (99 to 100%), as they should.

**7. How much leaks depends on the details.** Three later tests, one training run each, probed how sturdy finding 1 is.

- *How often the main part is allowed to see subject stories.* The published method lets it see 3 in 10. At 1 in 10 it answered 33% of the hidden facts; at 5 in 10, 97%. More exposure meant a better model and a bigger leak, in step.
- *The size of the add-ons.* With add-ons of the size the original authors used for this benchmark, the leak fell from 90% to 54%. Still a leak, but smaller.
- *How many facts there are.* When each subject had three heavily repeated facts instead of twelve, the main part learned none of them, with either size of add-on. The add-ons learned them all.

So the leak is not a fixed feature of the method. It appeared when a subject carried a lot of heavily repeated material, and it was smaller when the add-ons had more room. When it did appear, the usual check never noticed.

## Why the facts leaked

The main part learns from a text whenever training is allowed to adjust it using that text. The published method allows this in two situations:

- **On purpose, some of the time.** About 3 in 10 times, a labeled subject story is also used to adjust the main part. The authors chose this because it makes the whole model better, and they reported that it lets some subject knowledge through. Our test shows how much gets through for specific facts.
- **Whenever a story has no label.** With nothing to say where it belongs, the story adjusts everything.

Our adjusted version closes both. The main part is only ever adjusted using stories known to be ordinary. Subject stories and unlabeled stories adjust the add-ons only.

## What the fix costs

- **The add-on is weaker.** With the main part kept away from a subject, the add-on has to carry it alone. The model is somewhat worse at that subject even with the add-on switched on.
- **Unlabeled ordinary material is wasted.** Anything without a label is kept away from the main part, including harmless material. When a tenth of the ordinary stories were unlabeled, the main part was noticeably worse; at a quarter, clearly worse. Simply deleting the unlabeled material costs about the same.
- **Subjects blur together.** Unlabeled stories do not say which subject they belong to, so they teach all the add-ons at once. We could then remove all four subjects together, but not one while keeping the others.

The second round of tests found one more cost. Words that appear only in a subject’s material are never learned properly by the model as a whole, because the main part, which produces every word, never sees them. Even with the add-on switched on, the adjusted version answered only about 15% of the made-up-word facts, which is no better than guessing.

## What this does and does not show

**It shows** that this method, used as published, can leave specific information in the part of the model that is meant to be clean, and that the standard check can miss it. It also shows a way to prevent it, and what that costs.

**It does not show** how serious this is for real systems.

- Our model is tiny, thousands of times smaller than the ones in everyday use.
- Our facts were made easy to memorise: the same short sentence, repeated hundreds of times.
- Story subjects are a stand-in. Real sensitive knowledge is tangled up with useful knowledge in ways story subjects are not.
- Each result comes from three training runs of one small model, not from many models or many kinds of fact.

One more limit became clear in the later tests. The hidden facts are memorised sentences, not understanding. Even a model trained on everything could only answer when asked with the exact wording it was taught; asked in other words, it guessed. And facts repeated only a few times were not learned by any model. So this work shows that heavily repeated sentences can end up where they should not, undetected. It does not show what happens to knowledge that appears less often or in varied forms, which is closer to how real knowledge looks.

Others have studied nearby questions. One earlier study reached a similar conclusion about the published setting using different tests, and an earlier method showed that sending uncertain material to the removable part works about as well as deleting it. What is added here is the measurement on the method’s own test setup, with a check that the standard measurement would have passed.
