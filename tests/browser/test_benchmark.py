"""The Models screen shows the numbers in the release."""

import re

from playwright.sync_api import expect

from tests.browser.screens import SUPPORT
from trestlesort import contracts as c


def test_benchmark_shows_scores_and_class_support(visitor, metrics):
    visitor.landing()
    visitor.button("View benchmark").first.click()
    visitor.arrived("models")
    trade = metrics["tasks"]["trade"]
    chosen = trade["test"][trade["selected"]]
    expect(visitor.main).to_contain_text(f"{chosen['macro_f1']:.2f}")
    expect(visitor.main).to_contain_text(SUPPORT)
    for item in chosen["per_class"]:
        expect(visitor.main).to_contain_text(c.label_names("trade")[item["label"]])
        expect(visitor.main).to_contain_text(re.compile(rf"\b{item['support']}\b"))


def test_a_confusion_cell_lists_its_orders(visitor, metrics):
    wrong = [e for e in metrics["errors"] if e["task"] == "trade"]
    names = c.label_names("trade")
    visitor.open("models")
    if not wrong:
        expect(visitor.main).to_contain_text(re.compile("no (wrong|mistakes|errors)", re.I))
        return
    pair = (wrong[0]["true_label"], wrong[0]["predicted_label"])
    visitor.open_confusion_cell(names[pair[0]], names[pair[1]])
    for e in [e for e in wrong if (e["true_label"], e["predicted_label"]) == pair][:5]:
        expect(visitor.main).to_contain_text(e["work_order_id"])


def test_every_task_can_be_chosen(visitor, metrics):
    visitor.open("models")
    for task in ("issue", "priority", "trade"):
        info = metrics["tasks"][task]
        visitor.choose("target|task", c.load_taxonomy()["tasks"][task]["name"])
        expect(visitor.main).to_contain_text(f"{info['test'][info['selected']]['macro_f1']:.2f}")
