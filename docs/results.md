# Results

<!-- Written by scripts/build_report.py. Change the script or docs/finding.txt, not this file. -->

**Synthetic demonstration · Review all suggestions.** All work orders are made up.

Build <!--m:manifest.build_id-->6f49e4c270f9<!--/m-->, evaluated <!--m:metrics.created_at-->2026-12-31T09:07:23+00:00<!--/m-->, seed <!--m:manifest.seed:d-->2027<!--/m-->.

## Question

Can a short work order description suggest the trade, the type of issue and the review order, and can the unclear ones be sent to a person?

For trade, the chosen model reached a macro F1 of <!--m:tasks.trade.test.selected.macro_f1:.2f-->0.72<!--/m--> on held-out orders. Always guessing the most frequent trade reached <!--m:tasks.trade.test.baseline.macro_f1:.2f-->0.07<!--/m-->.

## Assumptions

- Every description comes from rules written for this project. No real work order was used.
- Labels follow from the scenario, not from a human reader.
- One scenario and all its wordings form a family. A family is never split.
- Review order is administrative. It says nothing about danger.

## Data

| Part | Work orders | Scenario families |
| --- | --- | --- |
| All | <!--m:counts.rows:,d-->3,000<!--/m--> | <!--m:counts.families:,d-->500<!--/m--> |
| Development | <!--m:counts.development_rows:,d-->2,400<!--/m--> | <!--m:counts.development_families:,d-->400<!--/m--> |
| Held-out test | <!--m:counts.test_rows:,d-->600<!--/m--> | <!--m:counts.test_families:,d-->100<!--/m--> |

| Check | Passed | Detail |
| --- | --- | --- |
| Columns | yes | 12 columns in the agreed order | <!--m:ok-->
| No blanks | yes | No blank text and no missing value | <!--m:ok-->
| Known labels | yes | Every label is in the taxonomy | <!--m:ok-->
| Unique IDs | yes | 3000 different IDs | <!--m:ok-->
| Unique descriptions | yes | No description appears twice, ignoring case and punctuation | <!--m:ok-->
| One label per family | yes | All wordings of a family share their labels | <!--m:ok-->
| Every class present | yes | Every trade, issue and review order is present | <!--m:ok-->
| No fixture rows | yes | Every row says synthetic&#95;rule | <!--m:ok-->
| Text length | yes | Longest text has 288 characters, limit 1000 | <!--m:ok-->
| No give-away words | yes | No trade name and no scenario code in any text | <!--m:ok-->
| Family counts | yes | 500 families, 6 wordings each, at least 100 families per trade | <!--m:ok-->
| Near duplicates | yes | Closest pair from different families scores 0.45, limit 0.80 | <!--m:ok-->
| Demo and challenge kept out | yes | None of the 25 demo and challenge texts is in the data | <!--m:ok-->
| Whole families in one part | yes | Each family and each text is in one part only | <!--m:ok-->
| Support in every part | yes | At least 15 families of every class in the test part and in each fold | <!--m:ok-->

Near-duplicate search between families listed <!--m:eda.near_duplicates.pairs.count:d-->10<!--/m--> pairs. The [data card](data-card.md) has the details.

## Candidates and trade-offs

All models used the same four development folds. The simplest model within the tie limit of the best mean macro F1 was chosen, before the held-out orders were opened.

![Mean macro F1 of every trade model on the development folds, with one small dot per fold](images/models.png)

| Trade model | Mean macro F1 | Std over folds | Mean accuracy | Fitting time, s |
| --- | --- | --- | --- | --- |
| Most frequent (baseline) | <!--m:tasks.trade.candidates.most_frequent.mean.macro_f1:.3f-->0.067<!--/m--> | <!--m:tasks.trade.candidates.most_frequent.std.macro_f1:.3f-->0.000<!--/m--> | <!--m:tasks.trade.candidates.most_frequent.mean.accuracy:.3f-->0.200<!--/m--> | <!--m:tasks.trade.candidates.most_frequent.fit_seconds:.1f-->0.5<!--/m--> |
| Logistic regression, words, C 0.5 | <!--m:tasks.trade.candidates.logreg_word_c05.mean.macro_f1:.3f-->0.564<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c05.std.macro_f1:.3f-->0.013<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c05.mean.accuracy:.3f-->0.565<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c05.fit_seconds:.1f-->0.7<!--/m--> |
| Logistic regression, words, C 2 | <!--m:tasks.trade.candidates.logreg_word_c2.mean.macro_f1:.3f-->0.573<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c2.std.macro_f1:.3f-->0.006<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c2.mean.accuracy:.3f-->0.574<!--/m--> | <!--m:tasks.trade.candidates.logreg_word_c2.fit_seconds:.1f-->0.9<!--/m--> |
| Logistic regression, characters, C 0.5 | <!--m:tasks.trade.candidates.logreg_char_c05.mean.macro_f1:.3f-->0.638<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c05.std.macro_f1:.3f-->0.023<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c05.mean.accuracy:.3f-->0.640<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c05.fit_seconds:.1f-->3.1<!--/m--> |
| Logistic regression, characters, C 2 | <!--m:tasks.trade.candidates.logreg_char_c2.mean.macro_f1:.3f-->0.647<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c2.std.macro_f1:.3f-->0.020<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c2.mean.accuracy:.3f-->0.649<!--/m--> | <!--m:tasks.trade.candidates.logreg_char_c2.fit_seconds:.1f-->3.8<!--/m--> |
| XGBoost, depth 3 | <!--m:tasks.trade.candidates.xgboost_d3.mean.macro_f1:.3f-->0.661<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d3.std.macro_f1:.3f-->0.023<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d3.mean.accuracy:.3f-->0.662<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d3.fit_seconds:.1f-->12.7<!--/m--> |
| XGBoost, depth 5 | <!--m:tasks.trade.candidates.xgboost_d5.mean.macro_f1:.3f-->0.662<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d5.std.macro_f1:.3f-->0.018<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d5.mean.accuracy:.3f-->0.663<!--/m--> | <!--m:tasks.trade.candidates.xgboost_d5.fit_seconds:.1f-->25.0<!--/m--> |
| Random forest, leaf 1 | <!--m:tasks.trade.candidates.forest_leaf1.mean.macro_f1:.3f-->0.671<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf1.std.macro_f1:.3f-->0.016<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf1.mean.accuracy:.3f-->0.673<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf1.fit_seconds:.1f-->7.1<!--/m--> |
| Random forest, leaf 3 **(chosen)** | <!--m:tasks.trade.candidates.forest_leaf3.mean.macro_f1:.3f-->0.673<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf3.std.macro_f1:.3f-->0.017<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf3.mean.accuracy:.3f-->0.675<!--/m--> | <!--m:tasks.trade.candidates.forest_leaf3.fit_seconds:.1f-->3.9<!--/m--> |

The chosen trade model is Random forest, leaf 3.

## Held-out results

| Target | Model | Macro F1 | <!--m:config.uncertainty.level:.0%-->95%<!--/m--> interval | Weighted F1 | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Trade | Random forest, leaf 3 | <!--m:tasks.trade.test.selected.macro_f1:.3f-->0.724<!--/m--> | <!--m:tasks.trade.test.selected.interval.low:.2f-->0.67<!--/m--> to <!--m:tasks.trade.test.selected.interval.high:.2f-->0.78<!--/m--> | <!--m:tasks.trade.test.selected.weighted_f1:.3f-->0.724<!--/m--> | <!--m:tasks.trade.test.selected.accuracy:.3f-->0.728<!--/m--> |
| Trade | Most frequent | <!--m:tasks.trade.test.baseline.macro_f1:.3f-->0.067<!--/m--> | <!--m:tasks.trade.test.baseline.interval.low:.2f-->0.04<!--/m--> to <!--m:tasks.trade.test.baseline.interval.high:.2f-->0.09<!--/m--> | <!--m:tasks.trade.test.baseline.weighted_f1:.3f-->0.067<!--/m--> | <!--m:tasks.trade.test.baseline.accuracy:.3f-->0.200<!--/m--> |
| Issue | Logistic regression, characters, C 2 | <!--m:tasks.issue.test.selected.macro_f1:.3f-->0.700<!--/m--> | <!--m:tasks.issue.test.selected.interval.low:.2f-->0.65<!--/m--> to <!--m:tasks.issue.test.selected.interval.high:.2f-->0.75<!--/m--> | <!--m:tasks.issue.test.selected.weighted_f1:.3f-->0.700<!--/m--> | <!--m:tasks.issue.test.selected.accuracy:.3f-->0.700<!--/m--> |
| Issue | Most frequent | <!--m:tasks.issue.test.baseline.macro_f1:.3f-->0.100<!--/m--> | <!--m:tasks.issue.test.baseline.interval.low:.2f-->0.07<!--/m--> to <!--m:tasks.issue.test.baseline.interval.high:.2f-->0.12<!--/m--> | <!--m:tasks.issue.test.baseline.weighted_f1:.3f-->0.100<!--/m--> | <!--m:tasks.issue.test.baseline.accuracy:.3f-->0.250<!--/m--> |
| Review order | Logistic regression, words, C 2 | <!--m:tasks.priority.test.selected.macro_f1:.3f-->0.913<!--/m--> | <!--m:tasks.priority.test.selected.interval.low:.2f-->0.85<!--/m--> to <!--m:tasks.priority.test.selected.interval.high:.2f-->0.96<!--/m--> | <!--m:tasks.priority.test.selected.weighted_f1:.3f-->0.939<!--/m--> | <!--m:tasks.priority.test.selected.accuracy:.3f-->0.942<!--/m--> |
| Review order | Most frequent | <!--m:tasks.priority.test.baseline.macro_f1:.3f-->0.237<!--/m--> | <!--m:tasks.priority.test.baseline.interval.low:.2f-->0.21<!--/m--> to <!--m:tasks.priority.test.baseline.interval.high:.2f-->0.26<!--/m--> | <!--m:tasks.priority.test.baseline.weighted_f1:.3f-->0.390<!--/m--> | <!--m:tasks.priority.test.baseline.accuracy:.3f-->0.550<!--/m--> |

The interval comes from drawing whole scenario families again and again. It covers chance in the test families, not the step to real work orders.

| Trade | Precision | Recall | F1 | Held-out orders |
| --- | --- | --- | --- | --- |
| Electrical | <!--m:tasks.trade.test.selected.per_class.electrical.precision:.2f-->0.65<!--/m--> | <!--m:tasks.trade.test.selected.per_class.electrical.recall:.2f-->0.50<!--/m--> | <!--m:tasks.trade.test.selected.per_class.electrical.f1:.2f-->0.57<!--/m--> | <!--m:tasks.trade.test.selected.per_class.electrical.support:d-->120<!--/m--> |
| Mechanical | <!--m:tasks.trade.test.selected.per_class.mechanical.precision:.2f-->0.71<!--/m--> | <!--m:tasks.trade.test.selected.per_class.mechanical.recall:.2f-->0.82<!--/m--> | <!--m:tasks.trade.test.selected.per_class.mechanical.f1:.2f-->0.76<!--/m--> | <!--m:tasks.trade.test.selected.per_class.mechanical.support:d-->120<!--/m--> |
| Plumbing | <!--m:tasks.trade.test.selected.per_class.plumbing.precision:.2f-->0.82<!--/m--> | <!--m:tasks.trade.test.selected.per_class.plumbing.recall:.2f-->0.77<!--/m--> | <!--m:tasks.trade.test.selected.per_class.plumbing.f1:.2f-->0.79<!--/m--> | <!--m:tasks.trade.test.selected.per_class.plumbing.support:d-->120<!--/m--> |
| Civil | <!--m:tasks.trade.test.selected.per_class.civil.precision:.2f-->0.81<!--/m--> | <!--m:tasks.trade.test.selected.per_class.civil.recall:.2f-->0.71<!--/m--> | <!--m:tasks.trade.test.selected.per_class.civil.f1:.2f-->0.76<!--/m--> | <!--m:tasks.trade.test.selected.per_class.civil.support:d-->120<!--/m--> |
| Carpentry | <!--m:tasks.trade.test.selected.per_class.carpentry.precision:.2f-->0.66<!--/m--> | <!--m:tasks.trade.test.selected.per_class.carpentry.recall:.2f-->0.84<!--/m--> | <!--m:tasks.trade.test.selected.per_class.carpentry.f1:.2f-->0.74<!--/m--> | <!--m:tasks.trade.test.selected.per_class.carpentry.support:d-->120<!--/m--> |

## Words or characters

Logistic regression only, best setting of each kind, mean and standard deviation over the development folds. "Words" means single words plus word pairs. Single words alone were not a candidate; see the unexpected finding below.

![Macro F1 of the best word model and the best character model for each target](images/word-vs-char.png)

| Target | Words and word pairs | Characters |
| --- | --- | --- |
| Trade | <!--m:studies.word_vs_char.trade.word.macro_f1_mean:.3f-->0.573<!--/m--> ± <!--m:studies.word_vs_char.trade.word.macro_f1_std:.3f-->0.006<!--/m--> | <!--m:studies.word_vs_char.trade.char.macro_f1_mean:.3f-->0.647<!--/m--> ± <!--m:studies.word_vs_char.trade.char.macro_f1_std:.3f-->0.020<!--/m--> |
| Issue | <!--m:studies.word_vs_char.issue.word.macro_f1_mean:.3f-->0.683<!--/m--> ± <!--m:studies.word_vs_char.issue.word.macro_f1_std:.3f-->0.022<!--/m--> | <!--m:studies.word_vs_char.issue.char.macro_f1_mean:.3f-->0.705<!--/m--> ± <!--m:studies.word_vs_char.issue.char.macro_f1_std:.3f-->0.008<!--/m--> |
| Review order | <!--m:studies.word_vs_char.priority.word.macro_f1_mean:.3f-->0.859<!--/m--> ± <!--m:studies.word_vs_char.priority.word.macro_f1_std:.3f-->0.024<!--/m--> | <!--m:studies.word_vs_char.priority.char.macro_f1_mean:.3f-->0.840<!--/m--> ± <!--m:studies.word_vs_char.priority.char.macro_f1_std:.3f-->0.011<!--/m--> |

## Learning curve

Each point uses that many development families. Three quarters of them train the model and one quarter scores it, four times over.

![Macro F1 against the number of development families](images/learning-curve.png)

| Development families | Work orders | Mean macro F1 | Std over folds |
| --- | --- | --- | --- |
| <!--m:studies.learning_curve.points.0.families:d-->80<!--/m--> | <!--m:studies.learning_curve.points.0.rows:,d-->480<!--/m--> | <!--m:studies.learning_curve.points.0.macro_f1_mean:.3f-->0.340<!--/m--> | <!--m:studies.learning_curve.points.0.macro_f1_std:.3f-->0.039<!--/m--> |
| <!--m:studies.learning_curve.points.1.families:d-->160<!--/m--> | <!--m:studies.learning_curve.points.1.rows:,d-->960<!--/m--> | <!--m:studies.learning_curve.points.1.macro_f1_mean:.3f-->0.463<!--/m--> | <!--m:studies.learning_curve.points.1.macro_f1_std:.3f-->0.022<!--/m--> |
| <!--m:studies.learning_curve.points.2.families:d-->240<!--/m--> | <!--m:studies.learning_curve.points.2.rows:,d-->1,440<!--/m--> | <!--m:studies.learning_curve.points.2.macro_f1_mean:.3f-->0.546<!--/m--> | <!--m:studies.learning_curve.points.2.macro_f1_std:.3f-->0.010<!--/m--> |
| <!--m:studies.learning_curve.points.3.families:d-->320<!--/m--> | <!--m:studies.learning_curve.points.3.rows:,d-->1,920<!--/m--> | <!--m:studies.learning_curve.points.3.macro_f1_mean:.3f-->0.631<!--/m--> | <!--m:studies.learning_curve.points.3.macro_f1_std:.3f-->0.018<!--/m--> |
| <!--m:studies.learning_curve.points.4.families:d-->400<!--/m--> | <!--m:studies.learning_curve.points.4.rows:,d-->2,400<!--/m--> | <!--m:studies.learning_curve.points.4.macro_f1_mean:.3f-->0.673<!--/m--> | <!--m:studies.learning_curve.points.4.macro_f1_std:.3f-->0.017<!--/m--> |

## Mistakes

![Share of held-out orders of each true trade that got each predicted trade](images/confusion.png)

| True trade, predicted as | Electrical | Mechanical | Plumbing | Civil | Carpentry |
| --- | --- | --- | --- | --- | --- |
| **Electrical** | <!--m:tasks.trade.test.selected.confusion.electrical.electrical:d-->60<!--/m--> | <!--m:tasks.trade.test.selected.confusion.electrical.mechanical:d-->20<!--/m--> | <!--m:tasks.trade.test.selected.confusion.electrical.plumbing:d-->13<!--/m--> | <!--m:tasks.trade.test.selected.confusion.electrical.civil:d-->9<!--/m--> | <!--m:tasks.trade.test.selected.confusion.electrical.carpentry:d-->18<!--/m--> |
| **Mechanical** | <!--m:tasks.trade.test.selected.confusion.mechanical.electrical:d-->8<!--/m--> | <!--m:tasks.trade.test.selected.confusion.mechanical.mechanical:d-->99<!--/m--> | <!--m:tasks.trade.test.selected.confusion.mechanical.plumbing:d-->0<!--/m--> | <!--m:tasks.trade.test.selected.confusion.mechanical.civil:d-->2<!--/m--> | <!--m:tasks.trade.test.selected.confusion.mechanical.carpentry:d-->11<!--/m--> |
| **Plumbing** | <!--m:tasks.trade.test.selected.confusion.plumbing.electrical:d-->6<!--/m--> | <!--m:tasks.trade.test.selected.confusion.plumbing.mechanical:d-->6<!--/m--> | <!--m:tasks.trade.test.selected.confusion.plumbing.plumbing:d-->92<!--/m--> | <!--m:tasks.trade.test.selected.confusion.plumbing.civil:d-->2<!--/m--> | <!--m:tasks.trade.test.selected.confusion.plumbing.carpentry:d-->14<!--/m--> |
| **Civil** | <!--m:tasks.trade.test.selected.confusion.civil.electrical:d-->12<!--/m--> | <!--m:tasks.trade.test.selected.confusion.civil.mechanical:d-->10<!--/m--> | <!--m:tasks.trade.test.selected.confusion.civil.plumbing:d-->5<!--/m--> | <!--m:tasks.trade.test.selected.confusion.civil.civil:d-->85<!--/m--> | <!--m:tasks.trade.test.selected.confusion.civil.carpentry:d-->8<!--/m--> |
| **Carpentry** | <!--m:tasks.trade.test.selected.confusion.carpentry.electrical:d-->6<!--/m--> | <!--m:tasks.trade.test.selected.confusion.carpentry.mechanical:d-->4<!--/m--> | <!--m:tasks.trade.test.selected.confusion.carpentry.plumbing:d-->2<!--/m--> | <!--m:tasks.trade.test.selected.confusion.carpentry.civil:d-->7<!--/m--> | <!--m:tasks.trade.test.selected.confusion.carpentry.carpentry:d-->101<!--/m--> |

On the development folds, <!--m:studies.mistakes.wrong_rows:,d-->779<!--/m--> of <!--m:studies.mistakes.rows:,d-->2,400<!--/m--> orders got a wrong trade. The most frequent mix-ups:

| True trade | Predicted | Orders | Scenario families |
| --- | --- | --- | --- |
| Electrical | Carpentry | <!--m:studies.mistakes.pairs.0.rows:d-->74<!--/m--> | <!--m:studies.mistakes.pairs.0.families:d-->38<!--/m--> |
| Electrical | Mechanical | <!--m:studies.mistakes.pairs.1.rows:d-->73<!--/m--> | <!--m:studies.mistakes.pairs.1.families:d-->29<!--/m--> |
| Carpentry | Electrical | <!--m:studies.mistakes.pairs.2.rows:d-->55<!--/m--> | <!--m:studies.mistakes.pairs.2.families:d-->29<!--/m--> |
| Electrical | Plumbing | <!--m:studies.mistakes.pairs.3.rows:d-->54<!--/m--> | <!--m:studies.mistakes.pairs.3.families:d-->21<!--/m--> |
| Civil | Carpentry | <!--m:studies.mistakes.pairs.4.rows:d-->53<!--/m--> | <!--m:studies.mistakes.pairs.4.families:d-->30<!--/m--> |

Examples from the held-out orders:

| Order | Description | True | Predicted | Top scores | Sent to a person |
| --- | --- | --- | --- | --- | --- |
| WO-0173 | Not sure who this goes to. They buried the pipe and drove a roller over the top. Will it sink in a year? We would like a number from whatever machine tells you that. | Civil | Plumbing | 0.75, next 0.08 | no | <!--m:ok-->
| WO-2157 | fan plinth crumbled, bolts out, recast. A routine clean was done there on Sunday | Civil | Mechanical | 0.59, next 0.25 | yes: low score | <!--m:ok-->
| WO-2787 | East wing: break out the crumbled fan base &amp; cast anothher. | Civil | Mechanical | 0.37, next 0.27 | yes: low score, close call | <!--m:ok-->

## What simple methods reach

Accuracy or share on development orders. The first three methods were not candidates. The table shows how much of the task a shortcut can solve, and how the chosen model copes without its strongest clues. In this table "held-out" means the development fold that was left out of training.

| Check | Value | What it is |
| --- | --- | --- |
| Best single word | <!--m:studies.easiness.0.value:.2f-->0.24<!--/m--> | Accuracy of one yes-or-no word rule, chosen on the training folds. | <!--m:ok-->
| Most telling word in each order | <!--m:studies.easiness.1.value:.2f-->0.71<!--/m--> | Accuracy when each order follows its own most one-sided word. | <!--m:ok-->
| Nearest neighbour | <!--m:studies.easiness.2.value:.2f-->0.27<!--/m--> | Accuracy when each order copies the trade of the closest order in the other folds. | <!--m:ok-->
| Strongest words hidden | <!--m:studies.easiness.3.value:.2f-->0.49<!--/m--> | Accuracy of forest&#95;leaf3 after hiding the 10 strongest words of each trade and training again. | <!--m:ok-->
| Orders about an asset not seen in training | <!--m:studies.easiness.4.value:.2f-->0.98<!--/m--> | Share of held-out orders whose asset is in no training family. | <!--m:ok-->
| Orders with an unseen asset word | <!--m:studies.easiness.5.value:.2f-->0.27<!--/m--> | Share of held-out orders with at least one asset word that no training order uses. | <!--m:ok-->
| Accuracy on unseen assets | <!--m:studies.easiness.6.value:.2f-->0.67<!--/m--> | Accuracy of forest&#95;leaf3 on the 2364 orders whose asset is in no training family. | <!--m:ok-->

Following only the most telling word of each order does at least as well as the chosen trade model on these folds. Made-up text rewards single give-away words more than real orders are likely to.

## Review burden

The threshold is <!--m:review.threshold:.2f-->0.60<!--/m-->. It has the highest coverage among the levels that reach <!--m:config.review.target_accuracy:.0%-->90%<!--/m--> accuracy on development orders with at least <!--m:config.review.min_accepted:d-->30<!--/m--> suggestions. An order also goes to a person when the top two scores are closer than <!--m:config.review.min_gap:.2f-->0.10<!--/m-->.

On held-out orders, <!--m:review.test.review_share:.0%-->74%<!--/m--> went to a person. Of the <!--m:review.test.accepted:d-->154<!--/m--> orders that got a suggestion, <!--m:review.test.error_rate_accepted:.1%-->6.5%<!--/m--> had a wrong trade.

| Reason | Held-out orders |
| --- | --- |
| No trade scored high enough. | <!--m:review.test.reasons.low_score:d-->446<!--/m--> |
| The top two trades are too close to call. | <!--m:review.test.reasons.close_call:d-->155<!--/m--> |

One order can have more than one reason.

![Coverage and accuracy on development orders for each score threshold](images/threshold.png)

| Threshold | Suggested | Coverage | Accuracy | Reaches the target |
| --- | --- | --- | --- | --- |
| <!--m:review.sweep.0.threshold:.2f-->0.40<!--/m--> | <!--m:review.sweep.0.accepted:d-->1389<!--/m--> | <!--m:review.sweep.0.coverage:.0%-->58%<!--/m--> | <!--m:review.sweep.0.accuracy:.1%-->82.5%<!--/m--> | no |
| <!--m:review.sweep.1.threshold:.2f-->0.45<!--/m--> | <!--m:review.sweep.1.accepted:d-->1155<!--/m--> | <!--m:review.sweep.1.coverage:.0%-->48%<!--/m--> | <!--m:review.sweep.1.accuracy:.1%-->85.3%<!--/m--> | no |
| <!--m:review.sweep.2.threshold:.2f-->0.50<!--/m--> | <!--m:review.sweep.2.accepted:d-->930<!--/m--> | <!--m:review.sweep.2.coverage:.0%-->39%<!--/m--> | <!--m:review.sweep.2.accuracy:.1%-->87.3%<!--/m--> | no |
| <!--m:review.sweep.3.threshold:.2f-->0.55<!--/m--> | <!--m:review.sweep.3.accepted:d-->689<!--/m--> | <!--m:review.sweep.3.coverage:.0%-->29%<!--/m--> | <!--m:review.sweep.3.accuracy:.1%-->89.1%<!--/m--> | no |
| <!--m:review.sweep.4.threshold:.2f-->0.60<!--/m--> | <!--m:review.sweep.4.accepted:d-->479<!--/m--> | <!--m:review.sweep.4.coverage:.0%-->20%<!--/m--> | <!--m:review.sweep.4.accuracy:.1%-->91.0%<!--/m--> | yes |
| <!--m:review.sweep.5.threshold:.2f-->0.65<!--/m--> | <!--m:review.sweep.5.accepted:d-->307<!--/m--> | <!--m:review.sweep.5.coverage:.0%-->13%<!--/m--> | <!--m:review.sweep.5.accuracy:.1%-->92.8%<!--/m--> | yes |
| <!--m:review.sweep.6.threshold:.2f-->0.70<!--/m--> | <!--m:review.sweep.6.accepted:d-->182<!--/m--> | <!--m:review.sweep.6.coverage:.0%-->8%<!--/m--> | <!--m:review.sweep.6.accuracy:.1%-->95.1%<!--/m--> | yes |
| <!--m:review.sweep.7.threshold:.2f-->0.75<!--/m--> | <!--m:review.sweep.7.accepted:d-->88<!--/m--> | <!--m:review.sweep.7.coverage:.0%-->4%<!--/m--> | <!--m:review.sweep.7.accuracy:.1%-->97.7%<!--/m--> | yes |
| <!--m:review.sweep.8.threshold:.2f-->0.80<!--/m--> | <!--m:review.sweep.8.accepted:d-->31<!--/m--> | <!--m:review.sweep.8.coverage:.0%-->1%<!--/m--> | <!--m:review.sweep.8.accuracy:.1%-->96.8%<!--/m--> | yes |
| <!--m:review.sweep.9.threshold:.2f-->0.85<!--/m--> | <!--m:review.sweep.9.accepted:d-->6<!--/m--> | <!--m:review.sweep.9.coverage:.0%-->0%<!--/m--> | <!--m:review.sweep.9.accuracy:.1%-->100.0%<!--/m--> | no |
| <!--m:review.sweep.10.threshold:.2f-->0.90<!--/m--> | <!--m:review.sweep.10.accepted:d-->0<!--/m--> | <!--m:review.sweep.10.coverage:.0%-->0%<!--/m--> | <!--m:review.sweep.10.accuracy:.1%-->not defined<!--/m--> | no |

## One unexpected finding

Adding word pairs made logistic regression worse at the trade. The benchmark's word features are single words plus word pairs. A check made after the evaluation, on development folds only, gave the same logistic regression single words alone: macro F1 rose from 0.57 to 0.67 for the trade, as good as the chosen forest. Lifting the limit of 5,000 terms did not help the pairs. For the review order it went the other way, 0.86 with pairs and 0.83 without, probably because its cues are phrases about dates and stopped work. The check is `scripts/followup_words.py`. It changed no model, threshold or published score. <!--m:ok-->

Facts computed from the same files:

- Trade: characters scored +0.074 macro F1 against words with word pairs. <!--m:ok-->
- Issue: characters scored +0.022 macro F1 against words with word pairs. <!--m:ok-->
- Review order: characters scored -0.019 macro F1 against words with word pairs. <!--m:ok-->
- The held-out macro F1 for trade was +0.051 against the development mean. <!--m:ok-->
- Issue was the hardest of the three targets on held-out orders. <!--m:ok-->
- 163 wrong trades came from 69 of the 100 held-out scenario families. <!--m:ok-->
- The review rule sent 153 of 163 wrong trades to a person. <!--m:ok-->
- The most frequent mix-up was electrical read as mechanical, 20 orders. <!--m:ok-->
- 20 of 163 wrong trades belong to families marked as ambiguous on purpose. <!--m:ok-->

## Limits

- Made-up text follows a limited set of patterns. Real orders are messier, and scores would very likely be lower.
- Families share equipment words, remarks and sentence patterns, which makes the test easier than it looks.
- The benchmark left out strong simple methods: single words without pairs, and one telling word per order.
- Scores are not probabilities and were not calibrated.
- Three separate models can give a combination that makes little sense.

## Next experiment

First, on new made-up scenarios, add single-word features and a one-word rule as candidates. Then collect a few hundred real, anonymised descriptions with labels from two independent readers. Measure how often the readers agree, then test the frozen models on that set without any tuning.

## Repeat it

```
python tasks.py verify
python tasks.py reproduce
python scripts/build_report.py --check
```
