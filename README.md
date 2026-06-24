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

### Recommended stack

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

### Dataset balance

| Label | Count | Share |
|-------|-------|-------|
| `analysis` | 108 | 53.2% |
| `reaction` | 95 | 46.8% |

## Baseline: Groq LLM Classification

Comments were classified in batches using the following prompt:

```text
You are classifying posts from /r/soccer.
Assign each post to exactly one of the following categories.

analysis: The post makes a structured argument backed by statistics, facts, or tactical observation.

reaction: An immediate emotional response to a specific event. Little to no argument — the post is expressing a feeling in the moment.

Respond with ONLY the label name.
Do not explain your reasoning.

Valid labels: analysis, reaction
```

## Evaluation Report

### Baseline Model

#### Per-class Metrics (Baseline)

| Label | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Analysis | 1.00 | 0.44 | 0.61 | 16 |
| Reaction | 0.62 | 1.00 | 0.77 | 15 |

**Accuracy:** 0.71

| Metric | Score |
|--------|-------|
| Macro Avg F1 | 0.69 |
| Weighted Avg F1 | 0.69 |

#### Observations

The baseline model struggles with the distinction between **analysis** and **reaction**. Analysis achieves very high precision but low recall, while reaction achieves high recall but relatively low precision. This suggests that the model is conservative when predicting analysis and tends to classify many comments as reaction instead.

#### Hypothesis

There appear to be more edge cases between analysis and reaction than initially expected. In particular, humour, sarcasm, and football-specific memes often blur the distinction between the two categories. Many comments contain football terminology or references to match events but are intended as jokes or emotional reactions rather than genuine analysis.

---

### Fine-Tuned Model

**Accuracy:** 0.903

#### Confusion Matrix (Test Set)

| | Predicted: Analysis | Predicted: Reaction |
|---|---|---|
| **True: Analysis** | 16 | 0 |
| **True: Reaction** | 3 | 12 |

#### Per-class Metrics (Fine-Tuned Model)

| Label | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Analysis | 0.84 | 1.00 | 0.91 | 16 |
| Reaction | 1.00 | 0.80 | 0.89 | 15 |

**Accuracy:** 0.90

| Metric | Score |
|--------|-------|
| Macro Avg F1 | 0.90 |
| Weighted Avg F1 | 0.90 |

#### Improvements

The fine-tuned model substantially improves performance across all metrics. Recall for analysis increases from **0.44 to 1.00**, while reaction precision improves from **0.62 to 1.00**. Overall accuracy rises from **71% to 90.3%**.

---

### Error Analysis

#### Wrong Predictions (3 / 31)

**#1**

> While the ball was on the ground too lol, can't even try to make a claim that he was trying to play the ball

- **True label:** reaction
- **Predicted label:** analysis (confidence: 0.54)

**#2**

> Just saw Haaland fall to his knees on MetLife Stadium.

- **True label:** reaction
- **Predicted label:** analysis (confidence: 0.51)

**#3**

> He just watched Salah's goal yesterday and decided it meant this one was fine too.

- **True label:** reaction
- **Predicted label:** analysis (confidence: 0.54)

#### Common Pattern

All three errors involve comments that contain football-related terminology or references to match events, but whose primary purpose is humour, sarcasm, or emotional reaction.

For example:

- **Comment #1** references a football action ("trying to play the ball"), which resembles analytical reasoning, but is mainly expressing disbelief and mockery.
- **Comment #2** uses a popular football meme format ("just saw X fall to his knees"), which is an emotional reaction rather than analysis.
- **Comment #3** references a previous refereeing decision, but the statement is sarcastic and intended as a joke rather than a reasoned argument.

These examples suggest that the model may be over-weighting signals commonly associated with analysis, including:

- References to football actions
- Mentions of players, referees, or match events
- Cause-and-effect language
- Football terminology

At the same time, the model may under-weight signals associated with reaction, including:

- Sarcasm
- Humour
- Memes
- Hyperbole
- Mockery
- Informal emotional expressions

#### Evidence from the Confusion Matrix

The confusion matrix shows that all errors are **reaction comments misclassified as analysis**. No analysis comments were predicted as reaction.

This pattern further supports the hypothesis that the model has learned strong analytical features and occasionally interprets humorous or sarcastic football comments as analytical discussion when football-specific terminology is present.

---

### Potential Improvements

To further improve classification performance:

1. **Increase the number of edge-case reaction examples** in the training dataset, particularly those involving humour, sarcasm, memes, and football-specific jokes.
2. **Balance the dataset more carefully**, ensuring that reaction examples containing football terminology are sufficiently represented.

By exposing the model to more of these difficult cases during training, it may learn to distinguish between comments that genuinely present reasoning and those that merely reference football events as part of a joke or reaction.

### Sample Classifications

| # | Text | True Label | Predicted Label | Confidence |
|---|------|------------|-----------------|------------|
| 1 | What? France haven't won the group. | reaction | reaction | 0.50 |
| 2 | I swear Austria only produces decent slow but versatile central midfielders that can also play right-back, left-mid, defensive midfield, and attacking midfield, plus Arnautović. | analysis | analysis | 0.57 |
| 3 | Classic AFC. | reaction | reaction | 0.54 |
| 4 | Yes. | reaction | reaction | 0.56 |
| 5 | Assist straight out of that Welbeck compilation. | reaction | reaction | 0.52 |

A random sample of five classifications is shown here, and all are correct. Sudden emotional text is labeled as reaction, while a thought-out opinion such as example 2 is labeled as analysis. This matches expected behaviour.

## Reflection

The model captured analysis text and its signals very well. It also did a decent job on reaction. However, there are instances of bias or overfitting towards analysis, possibly due to a slightly higher number of analysis examples in the dataset. It failed at times to capture the right emotion, such as humour and sarcasm.

## Specs

The specs helped me think through the whole project in advance, so I have a map in my mind of what I am doing at each stage.

## AI Usage

- **Label stress-testing:** I gave ChatGPT the label descriptions and edge cases and asked it to produce 5–10 posts that sit at the boundary between two labels. This was used in training and testing.
- **Cleaning:** I provided ChatGPT with batches of copied Reddit comments and asked it to clean them and return just the text.
- **Annotation assistance:** I gave Claude the label descriptions and edge cases and asked it to pre-label the dataset, then manually verified the labels.
- **Failure analysis:** I gave ChatGPT the list of wrong predictions and asked it to identify patterns in the failures — specifically whether the claim was triggered by an event or was a carefully thought-out idea.
