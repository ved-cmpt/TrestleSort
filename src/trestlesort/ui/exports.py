"""CSV downloads. Every file says that its data is synthetic."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

DATA_SOURCE = "synthetic demonstration data"
REVIEW_COLUMNS = (
    "job_id",
    "trade",
    "issue",
    "review_order",
    "label_source",
    "reviewed_at",
    "comment",
    "trade_suggestion_seen_before_review",
)
_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")


def safe_cell(value: Any) -> Any:
    """Stop a spreadsheet from reading text as a formula. Plain numbers stay numbers."""
    if not isinstance(value, str) or _NUMBER.fullmatch(value):
        return value
    risky = value.startswith(("\t", "\r", "\n")) or value.lstrip()[:1] in tuple("=+-@＝＋－＠")
    return f"'{value}" if risky else value


def to_csv(rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([*columns, "data_source"])
    for row in rows:
        writer.writerow([*(safe_cell(row.get(name, "")) for name in columns), DATA_SOURCE])
    return out.getvalue().encode("utf-8")


def metric_rows(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Long form of every published score: one number per row."""
    out: list[dict[str, Any]] = []

    def add(target: str, model: str, split: str, fold: Any, label: str, metric: str, value: Any, rows: Any) -> None:
        out.append(dict(zip(METRIC_COLUMNS, (target, model, split, fold, label, metric, value, rows), strict=True)))

    names = ("macro_f1", "weighted_f1", "accuracy")
    for target, task in metrics["tasks"].items():
        for item in task["candidates"]:
            total = sum(fold["rows"] for fold in item["folds"])
            for fold in item["folds"]:
                for name in names:
                    add(target, item["id"], "development", fold["fold"], "", name, fold[name], fold["rows"])
            for name in names:
                add(target, item["id"], "development", "mean", "", name, item["mean"][name], total)
                add(target, item["id"], "development", "std", "", name, item["std"][name], total)
        for model, result in task["test"].items():
            for name in names:
                add(target, model, "held-out", "", "", name, result[name], result["rows"])
            for part in result["per_class"]:
                for name in ("precision", "recall", "f1"):
                    add(target, model, "held-out", "", part["label"], name, part[name], part["support"])
    for split, key in (("development", "development"), ("held-out", "test")):
        stats = metrics["review"][key]
        for name in ("coverage", "review_share", "accuracy_accepted", "macro_f1_accepted"):
            add("trade", "review rule", split, "", "", name, stats[name], stats["rows"])
    return out


METRIC_COLUMNS = ("target", "model", "split", "fold", "label", "metric", "value", "rows")
