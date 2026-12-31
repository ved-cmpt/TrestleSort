# Data card

Synthetic work orders for the TrestleSort demonstration. No real order, person, site or company is in here.

## At a glance

- **Source:** scenarios written by hand for this project, in `data/source/scenarios/`, one file per trade.
- **Made by:** `python -m trestlesort.data --out DIR`, seed 2027, set in `config/run.json`.
- **Row:** one wording of one work order. Six wordings of the same scenario make a family.
- **Labels:** set by the scenario's author through a rule (`label_source` is `synthetic_rule`). Nobody labelled the finished texts independently.
- **Same bytes every time:** the same seed gives identical files on every run. Files are UTF-8 with LF line endings.

## Measured numbers

This table is written by `python -m trestlesort.data.card` from the real output. Do not edit it by hand.

<!-- measured:start -->
| Measure | Value |
|---|---|
| All data | 500 families, 3000 rows |
| Development part | 400 families, 2400 rows |
| Test part | 100 families, 600 rows |
| Families marked ambiguous | 37 |
| Electrical, development | 80 families, 480 rows |
| Mechanical, development | 80 families, 480 rows |
| Plumbing, development | 80 families, 480 rows |
| Civil, development | 80 families, 480 rows |
| Carpentry, development | 80 families, 480 rows |
| Installation, development | 100 families, 600 rows |
| Inspection, development | 100 families, 600 rows |
| Repair, development | 100 families, 600 rows |
| Replacement, development | 100 families, 600 rows |
| Routine, development | 220 families, 1320 rows |
| Scheduled, development | 120 families, 720 rows |
| Expedited, development | 60 families, 360 rows |
| Words per description, development | 5 to 57, median 25, mean 24.74 |
| Closest pair of families, development | 0.45 (limit 0.80) |
| Check: Columns | 12 columns in the agreed order |
| Check: No blanks | No blank text and no missing value |
| Check: Known labels | Every label is in the taxonomy |
| Check: Unique IDs | 3000 different IDs |
| Check: Unique descriptions | No description appears twice, ignoring case and punctuation |
| Check: One label per family | All wordings of a family share their labels |
| Check: Every class present | Every trade, issue and review order is present |
| Check: No fixture rows | Every row says synthetic_rule |
| Check: Text length | Longest text has 288 characters, limit 1000 |
| Check: No give-away words | No trade name and no scenario code in any text |
| Check: Family counts | 500 families, 6 wordings each, at least 100 families per trade |
| Check: Near duplicates | Closest pair from different families scores 0.45, limit 0.80 |
| Check: Demo and challenge kept out | None of the 25 demo and challenge texts is in the data |
| Check: Whole families in one part | Each family and each text is in one part only |
| Check: Support in every part | At least 15 families of every class in the test part and in each fold |
| Challenge texts, for reading only | 20 |
| Difficulty probe, trade | macro F1 0.57 (folds 0.57, 0.57, 0.59, 0.56) |
| Difficulty probe, issue | macro F1 0.68 (folds 0.66, 0.67, 0.69, 0.71) |
| Difficulty probe, review order | macro F1 0.86 (folds 0.88, 0.84, 0.84, 0.89) |
<!-- measured:end -->

## How a row is made

1. A scenario gives an asset, an action and nine hand-written lines: statements, follow-ups, asks, one short form, one indirect description and one remark about a neighbouring item, often from another trade.
2. Each trade has the same number of scenarios for each issue.
3. Review order is dealt out by seeded shuffle, 55% routine, 30% scheduled and 15% expedited in every trade. It says nothing about the trade.
4. Every family gets one cue for its review order, from lists shared by all trades. An expedited cue says that work has stopped. A scheduled cue names a date, often with a visit or a handover. A routine cue says nothing is waiting, and some routine wordings have no cue at all. Some routine cues mention past stops or past dates on purpose.
5. Six wordings are built from sentence patterns shared by all trades: two statements, two asks, one short form and one indirect description. Place, neighbour and background remarks come and go.
6. A share of the texts gets a typing slip, shorthand or no capitals, at the same rates for every label.
7. All rows are shuffled before they get a `work_order_id`, so the ID says nothing about family or label. Site and time are drawn at random.

## Files and columns

`work_orders.csv`, one row per description:

| Column | Meaning |
|---|---|
| `work_order_id` | `WO-0001` and up, unique |
| `family_id` | `F-0001` and up, one scenario and all its wordings |
| `site_id` | Fictional site code |
| `opened_at` | ISO 8601 time with offset, fictional |
| `description` | The text. The only column a model may read |
| `trade_label` | electrical, mechanical, plumbing, civil or carpentry |
| `issue_label` | installation, inspection, repair or replacement |
| `priority_label` | routine, scheduled or expedited. Administrative review order only |
| `label_source` | Always `synthetic_rule` |
| `generator_version` | Version of the generator |
| `split` | development or test |
| `fold` | 0 to 3 in development, -1 in test |

`families.csv` has the labels, `asset`, `action`, `context` and `ambiguous` for each family. `splits.csv` has `family_id`, `split` and `fold`. `eda.json` holds the summaries. `challenge.csv` holds separately written texts with a `kind` (novel, multi_trade or irrelevant) and a `note`.

## Checks

The build stops, and writes nothing, on any of these: blank text, an unknown label, a repeated ID, a repeated description (ignoring case and punctuation), different labels inside a family, a missing class, a fixture row, a text over the length limit, a trade name or code in a text, a wrong family size, too few families, two families that are too much alike, a demo or challenge text in the data, a family in two parts, or a class with fewer than five families in the test part or in any fold.

Likeness is the share of five-character runs that two texts have in common (Jaccard). It is checked for every pair of rows from different families, before the split.

## Split

- The split is by family, never by row. All six wordings go together.
- Each trade gives exactly 20% of its families to the test part. The rest go into four folds.
- Families start in a seeded random part. Two families of one trade then swap places whenever that spreads issue and review order more evenly. Only labels are used for this, never a text, model or score.
- Length, token and likeness summaries in `eda.json` use development rows only.

## Difficulty

A plain word model (TF-IDF and logistic regression) was run on the development folds while the library was written, to find shortcuts and odd regularities. Each run left out the test part of its own version. The split was made again whenever the library or the split method changed, so some families that are now in the test part were in development folds during this work. No model setting was chosen here, and the probe is not a benchmark result.

- In the first library of 300 families almost no kind of equipment came up twice, which is not how a real backlog looks. The probe reached a trade macro F1 of 0.41 and was still climbing with more data. Another 200 scenarios were added in which common equipment comes back in new situations. <!--m:ok-->
- Review order then reached 0.95, because a short list of stock sentences was used again and again. The lists were made about twice as long, with more misleading phrases, and it fell.
- The strongest words were read for each label. They are equipment, materials and actions, not places, times or template words. Plain label words such as "repair" appear in few texts and in every class.

## Limits

- **Synthetic text is easier than real orders.** All texts come from one author and one set of patterns. Each has one fault, one trade and a label that was decided first. Wordings of a family share phrases. Review order cues are always stated in full sentences or clear short forms.
- Real orders have several jobs in one text, wrong or missing details, local names, codes, other languages and labels that people disagree on.
- A score on this data says nothing about how a model would do on real work orders. That needs separate checking on real, labelled orders.
- Ambiguous families were marked by the author while writing. The mark is a note for reading errors, not a measured disagreement.
- The class shares are design choices, not estimates of any real workload.

## Left out

Photos, attachments, costs, assets registers, names, phone numbers, real addresses, emergencies and safety advice. Review order is not a judgement about danger.
