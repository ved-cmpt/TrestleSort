# TrestleSort

**Which trade should review this work order?**

TrestleSort reads a short work order description and suggests a trade, an issue type and a review order. When the wording is unclear, it says why and sends the order to a person.

![Triage screen with a suggested trade and its scores](docs/images/triage-desktop.png)

> **Synthetic demonstration · Review all suggestions.** Every work order here is made up. No company supplied data or uses this tool, and nothing in it judges danger.

## Results

Measured once on work orders from scenarios the models had never seen.

| Target | Chosen model | Macro F1, held out | Baseline |
|---|---|---|---|
| Trade | Random forest on words | <!--m:tasks.trade.test.selected.macro_f1:.2f-->0.72<!--/m--> | <!--m:tasks.trade.test.baseline.macro_f1:.2f-->0.07<!--/m--> |
| Issue | Logistic regression on characters | <!--m:tasks.issue.test.selected.macro_f1:.2f-->0.70<!--/m--> | <!--m:tasks.issue.test.baseline.macro_f1:.2f-->0.10<!--/m--> |
| Review order | Logistic regression on words | <!--m:tasks.priority.test.selected.macro_f1:.2f-->0.91<!--/m--> | <!--m:tasks.priority.test.baseline.macro_f1:.2f-->0.24<!--/m--> |

The baseline always guesses the most frequent label. The review rule is strict: <!--m:review.test.review_share:.0%-->74%<!--/m--> of held-out orders went to a person. Of the <!--m:review.test.accepted:d-->154<!--/m--> trades it did suggest, <!--m:review.test.accuracy_accepted:.0%-->94%<!--/m--> were right.

**What surprised us:** adding word pairs made logistic regression worse at the trade. With single words alone, tried after the evaluation on development folds, it matches the chosen forest. [Results](docs/results.md) has the details, and the simple methods the benchmark should have included.

See [results](docs/results.md), [data card](docs/data-card.md) and [model card](docs/model-card.md).

## Run it

Needs Python 3.11. No account, key, GPU or paid service.

Windows PowerShell:

```powershell
git clone https://github.com/ved-cmpt/TrestleSort.git
cd TrestleSort
py -3.11 tasks.py setup
py -3.11 tasks.py serve --port 8501
```

Linux and macOS: `make setup`, then `make serve PORT=8501`.

| Command | What it does |
|---|---|
| `tasks.py setup` | Creates `.venv` and installs the locked packages and a test browser |
| `tasks.py demo` | Checks the release bundle, or builds it if something it depends on changed |
| `tasks.py test` | Unit, data, leakage, numerical and screen tests |
| `tasks.py verify` | Recalculates the scores from the saved predictions, matches the tagged numbers in the docs and runs the browser checks |
| `tasks.py reproduce` | Rebuilds everything in a separate folder and compares it with the release |
| `tasks.py track` | Opens the local experiment log |

## How it works

```mermaid
flowchart LR
  A[Scenario library] --> B[Work orders]
  B --> C{Split by scenario}
  C -->|80%| D[Four development folds]
  D --> E[Choose model and review rule]
  E --> F[Lock the choice]
  C -->|20%| G[Test once]
  F --> G
  G --> H[Release bundle]
  H --> I[App]
```

- All wordings of one scenario stay on the same side of the split.
- The models, threshold and split were locked before the test rows were scored.
- `scripts/verify_release.py` recalculates the scores without using the training code.
- The app only reads the bundle. It never trains, and reviews stay in the visitor's session.

## Limits

Made-up text follows patterns that real requests don't, so these scores say little about real work orders. Scores are not probabilities. Real use would need real, independently labelled orders and a new evaluation.

## Licence

Code: [MIT](LICENSE). Overpass font: [SIL Open Font License](static/fonts/OFL.txt).
