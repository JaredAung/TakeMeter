# Take Meter

A fine-tuned text classifier that evaluates discourse quality in an online community of your choosing.

## Goals

By completing this project, you will be able to:

- Design a label taxonomy for a classification task, including edge case handling.
- Curate and annotate a training dataset from real-world text.
- Run a fine-tuning pipeline and produce a usable model.
- Evaluate model performance with appropriate metrics and interpret failure modes.
- Articulate the gap between what a model learns and what you intended it to learn.

## Tools and Setup

This project uses a free tool stack — no paid subscriptions or API credits required beyond your existing Groq account.

### Recommended Stack

| Component | Tool | Notes |
|-----------|------|-------|
| Base model | `distilbert-base-uncased` | HuggingFace — free to download, no account needed |
| Fine-tuning | Google Colab (free GPU) | Free T4 GPU; fine-tuning DistilBERT on 200 examples takes ~5–15 min |
| Training libraries | `transformers` + `datasets` + `scikit-learn` | Pre-installed on Colab — no setup needed |
| Baseline LLM | Groq (`llama-3.3-70b-versatile`) | Free tier — same account as Projects 1–2 |

## Community

I am a big soccer/football fan, so the topic is very interesting for me. I also believe the data are plentiful and varied enough. It would be interesting to use the data to see whether a take is a carefully analyzed argument or a spur-of-the-moment reaction.

## Taxonomy

### `analysis`

The post makes a structured argument backed by statistics, facts, or tactical observation. Avid football fans have their own analysis for game tactics.

**Examples:**

- His general play for England has been poor for a while and he's been pretty anonymous in games, but he seems to pop up for one or two moments per match that results in a goal quite frequently which makes it hard to come out and criticise him too much without looking biased against him. Maybe a move further back would help him get into the game more
- Captaining Arsenal to their first Prem in 22 years and his country to their first knockout round in 28 years, not a bad month for Odegaard lol

### `reaction`

An immediate emotional response to a specific event. Little to no argument — the post is expressing a feeling in the moment.

**Examples:**

- Give it to Konsa for getting away with a red.
- VAR is the player of the match for England after that atrocious penalty call.

## Hard Edge Cases

There should be good separation between reaction and analysis. In the case where the distinction is blurry, semantic context will be used to determine whether the claim is in reaction to a certain event or just a well-thought opinion.

## Data Collection Plan

Use Reddit `/r/soccer` and copy user comments into `data.csv`. Use an LLM to pre-label, then manually verify the labels. Aim for a good balance across both labels — if either label is underrepresented, look for comments that fit that label from the subreddit.

## Evaluation Metrics

Since this is a classification model, the best metrics to look at are the confusion matrix and metrics like accuracy, precision, recall, and F1.

## Definition of Success

If the metrics are healthy and testing on unseen data produces correct results, the model is fit to be deployed.

### Target Metrics (Held-Out Test Set)

| Metric | Minimum | Stretch Goal |
|--------|---------|--------------|
| Macro F1 (primary) | ≥ 0.70 | ≥ 0.75 |
| Weighted F1 | ≥ 0.70 | ≥ 0.80 |
| Accuracy | ≥ 0.70 | ≥ 0.80 |
| Per-class F1 (each label) | ≥ 0.55 | ≥ 0.70 |

### Baselines to Beat

- Majority-class classifier (~50% accuracy if balanced)
- Groq zero-shot LLM baseline — fine-tuned model should beat it by **≥ 5 points macro F1**

### Confusion Matrix Checks

- Strong diagonal — most predictions match the true label
- Expected confusions mainly at the `analysis` ↔ `reaction` boundary — clear cases of each should rarely be misclassified
- No collapsed class — every label is predicted at a reasonable rate

### Qualitative Check

Manually review 20–30 unseen comments. The model should be mostly correct on clear cases, with errors concentrated in the known blurry boundary between `analysis` and `reaction`.

## AI Usage

- **Label stress-testing:** Give ChatGPT the label descriptions and edge cases and ask it to produce 5–10 posts that sit at the boundary between two labels. Use these in training and testing.
- **Annotation assistance:** Give Claude the label descriptions and edge cases and ask it to pre-label the dataset, then manually verify the labels.
- **Failure analysis:** Give ChatGPT the list of wrong predictions and ask it to identify patterns in the failures — specifically whether the claim was triggered by an event or is a carefully thought-out idea.
