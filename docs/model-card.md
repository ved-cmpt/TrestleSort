# Model card

TrestleSort reads a short work order and suggests a trade, an issue type and a review order. A person checks every suggestion.

Synthetic demonstration · Review all suggestions

> Numbers marked **not measured yet** are filled in from `release/metrics.json` and `release/studies.json` after the locked evaluation.

## Purpose

The project asks which trade should review a work order, and how often a simple model gets this wrong. All orders are made up. "Review order" is administrative only and says nothing about danger.

## Input and output

- **Input:** the description. Site, date, identifiers and family are never features.
- **Output:** for each of the three tasks, every label with a score, highest first. The trade also gets a review decision with reasons.
- **Scores are uncalibrated and are not probabilities.** A score of 0.8 does not mean "right 80% of the time".

## Features

1. Unicode NFKC, plain quotes and hyphens, lowercase, single spaces.
2. NLTK's regular expression tokenizer with the pattern in `config/run.json`. Negations, numbers and short forms such as `ahu-3` are kept. Nothing is downloaded.
3. TF-IDF over one or two words, or over 3 to 5 characters. A term must appear in two training rows. Vocabulary and weights come from the training part of each fold only.

## Candidates

| Model | Features | Tasks | Complexity |
|---|---|---|---|
| Most frequent label (baseline) | none used | all | 0 |
| Logistic regression, C 0.5 and 2 | words | all | 1 |
| Logistic regression, C 0.5 and 2 | characters | all | 2 |
| XGBoost, depth 3 and 5 | words | trade | 3 |
| Random forest, leaf 1 and 3 | words | trade | 4 |

Logistic regression and the random forest weight the labels equally. XGBoost does not. Seeds are fixed, each fit uses one thread, and every candidate gets the same four folds.

## How a model is chosen

The highest mean macro F1 over the four development folds leads. Candidates within 0.01 of it count as tied. Among those, the lowest complexity wins, then the higher mean, then the id in alphabetical order. The test rows play no part.

## How the review rule works

A suggestion goes to a person when at least one of these holds:

| Reason | Meaning |
|---|---|
| `blank` | No words at all. No label is suggested |
| `too_short` | Fewer than 3 words |
| `unknown_words` | Fewer than 2 different words that the model knows |
| `low_score` | The top trade scores below the threshold |
| `close_call` | The top two trades are less than 0.10 apart |
| `no_threshold` | No threshold met the target, so everything is reviewed |

The threshold comes from the out-of-fold scores of the chosen trade model. From 0.40 to 0.90 in steps of 0.05, it is the value that accepts the most orders while at least 90% of them are right and at least 30 are accepted. The lower value wins a tie.

## Measures

- **Precision, recall, F1** per label. A 0/0 counts as 0.
- **Macro F1:** the plain average of F1 over all labels. **Weighted F1** weights by the number of rows.
- **Fold spread:** the population standard deviation over four folds.
- **Interval:** whole families of the test set are drawn again 1,000 times with replacement. The range holds the middle 95% of macro F1. It does not cover the choice of model or of made-up data.
- **Coverage:** orders without a review reason, divided by all orders. **Review share** is the rest.

## Results

| Task | Chosen model | Development macro F1, mean ± spread | Test macro F1 (interval) | Baseline test macro F1 |
|---|---|---|---|---|
| Trade | not measured yet | not measured yet | not measured yet | not measured yet |
| Issue | not measured yet | not measured yet | not measured yet | not measured yet |
| Review order | not measured yet | not measured yet | not measured yet | not measured yet |

| Review rule | Development | Test |
|---|---|---|
| Threshold | not measured yet | same value |
| Coverage | not measured yet | not measured yet |
| Accuracy of accepted orders | not measured yet | not measured yet |

- Most common mix-up: not measured yet
- Words against characters: not measured yet
- More families, better scores? not measured yet
- How far simple tricks get (one word, nearest neighbour): not measured yet

## Saved model

Models are stored as JSON and plain number arrays, never as pickle. XGBoost, if chosen, uses its own JSON format. Loading checks versions, sizes, hashes, shapes and values. The app needs only NumPy and NLTK to make suggestions. The build stops if any test row scores differently after saving and loading, beyond 0.00001.

## Suitable use

- Learning how text classification, family splits and review rules work
- Trying the review flow with fictional orders

## Not suitable

- Real dispatch, staffing or safety decisions
- Finding dangerous conditions
- Real or private work orders

## Limits

- The orders share generation rules, so they are easier than real ones. A high score here does not carry over.
- Labels come from the rules that wrote the text. No person confirmed them.
- English only. Accented letters split words.
- One order gets one trade, even when the work needs two.
- `unknown_words` counts known words, not meaning. An order about something else can pass if it uses common words.
- The accuracy target is met on development rows. It is not a promise for new orders.

## Ideas

- Test on real, independently labelled orders before any other use
- Calibrate the scores and check them by trade
- Allow more than one trade per order
- Choose separate thresholds per trade once there is enough data
