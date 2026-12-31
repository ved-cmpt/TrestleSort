"""Every screen renders, states its limits, and copes with a missing release."""

import re

import pytest
from conftest import MENU, Site

from trestlesort import contracts as c
from trestlesort.ui import benchmark, charts, parts
from trestlesort.ui.shell import NOTICE, WAITING


def test_landing_shows_measured_facts_and_opens_the_app(site, bundle):
    metrics = c.load_json(bundle / c.METRICS)
    test = metrics["tasks"]["trade"]["test"][metrics["tasks"]["trade"]["selected"]]
    assert f"<b>{metrics['counts']['rows']:,}</b>" in site.html
    assert f"<b>{test['macro_f1']:.2f}</b>" in site.html
    assert NOTICE in site.html and WAITING not in site.html
    assert site.html.count("<h1") == 1
    assert "WO-" not in site.html
    site.click("try_order")
    assert site.at.title[0].value == "Triage"


@pytest.mark.parametrize("screen", MENU)
def test_each_screen_renders_with_one_title_and_the_notice(site, screen):
    site.open(screen)
    assert len(site.at.title) == 1 and "<h1" not in site.html
    assert NOTICE in site.html
    assert "Test fixture" in site.html
    assert WAITING not in site.html
    assert "nan" not in site.html.lower().split()


@pytest.mark.parametrize("task", c.TASKS)
def test_models_screen_shows_the_numbers_of_the_bundle(site, bundle, task):
    site.open("models")
    site.at.session_state["model_task"] = task
    site.at.run()
    site.check()
    info = c.load_json(bundle / c.METRICS)["tasks"][task]
    chosen = info["test"][info["selected"]]
    assert f"{chosen['rows']:,} held&#45;out orders right" in site.html
    cells = {b.key: b for b in site.at.button if b.key and b.key.startswith("cell_")}
    assert len(cells) == len(info["labels"]) ** 2
    for true, row in zip(info["labels"], chosen["confusion"], strict=True):
        for predicted, n in zip(info["labels"], row, strict=True):
            cell = cells[f"cell_{true}_{predicted}"]
            assert cell.label.split()[0] == str(n) and cell.disabled == (n == 0)


def test_a_matrix_cell_lists_exactly_its_orders(site):
    site.open("models")
    cell = next(b for b in site.at.button if b.key and b.key.startswith("cell_") and not b.disabled)
    count = int(cell.label.split()[0])
    site.click(cell.key)
    assert f"{count} orders." in site.html and "read as" in site.html
    site.click(cell.key)
    assert not site.state["matrix_cell"]


def test_no_mistakes_points_to_a_harder_example(bundle):
    metrics = c.load_json(bundle / c.METRICS)
    metrics["errors"] = []
    c.dump_json(bundle / c.METRICS, metrics)
    _seal(bundle)
    site = Site().open("models")
    assert "No mistakes on the held-out orders" in site.html
    site.click("go_harder")
    assert site.at.title[0].value == "Triage" and site.state["result"][1].needs_review


def _seal(bundle):
    manifest = c.load_json(bundle / c.MANIFEST)
    manifest["artifacts"] = c.build_artifact_index(bundle)
    c.dump_json(bundle / c.MANIFEST, manifest)


def _is_calm(site):
    assert WAITING in site.html
    for screen in MENU:
        site.open(screen)
        assert (WAITING in site.html) == (screen != "method")
        assert "Traceback" not in site.html


def test_missing_bundle_gives_a_calm_message(monkeypatch, tmp_path):
    monkeypatch.setenv("TRESTLESORT_RELEASE", str(tmp_path / "nothing"))
    site = Site()
    _is_calm(site)
    assert str(tmp_path) not in site.html


@pytest.mark.parametrize("damage", ["changed", "removed", "manifest"])
def test_damaged_bundle_gives_a_calm_message(bundle, damage):
    if damage == "changed":
        (bundle / c.QUEUE).write_text("broken", encoding="utf-8")
    elif damage == "removed":
        (bundle / c.METRICS).unlink()
    else:
        (bundle / c.MANIFEST).write_text("{", encoding="utf-8")
    _is_calm(Site())


def test_fixture_is_refused_unless_it_is_allowed(bundle, monkeypatch):
    monkeypatch.delenv("TRESTLESORT_ALLOW_FIXTURE")
    _is_calm(Site())


def test_fixture_stays_refused_after_another_visitor_was_allowed(bundle, monkeypatch):
    assert "Test fixture" in Site().html
    monkeypatch.delenv("TRESTLESORT_ALLOW_FIXTURE")
    assert WAITING in Site().html


def test_common_mix_ups_that_tie_are_all_named():
    info = {"labels": ["installation", "inspection", "repair"]}
    grid = [[5, 1, 0], [3, 5, 0], [3, 0, 5]]
    chosen = {"accuracy": 15 / 22, "rows": 22, "confusion": grid}
    base = {"accuracy": 0.5, "rows": 22}
    text = benchmark.sentence("issue", info, chosen, base)
    assert "mix-ups are inspection read as installation and repair read as installation (3 orders each)" in text
    grid[2][0] = 2
    assert "mix-up is inspection read as installation (3 orders)" in benchmark.sentence("issue", info, chosen, base)


def test_histogram_shares_follow_the_counts():
    counts = [114, 355, 403, 0, 4]
    html = charts.histogram([{"low": i, "high": i, "rows": n} for i, n in enumerate(counts)], "x")
    shares = [float(s) for s in re.findall(r"--share:([\d.]+)", html)]
    assert shares == pytest.approx([n / 403 for n in counts], abs=1e-4)


def test_model_chart_uses_a_close_labelled_scale():
    def row(low, mean, high, kind="other"):
        return {"name": "a", "note": "b", "low": low, "mean": mean, "high": high, "kind": kind}

    rows = [row(0.550, 0.564, 0.579), row(0.656, 0.673, 0.702, "selected"), row(0.067, 0.067, 0.067, "baseline")]
    start, end, step = charts.dot_scale(rows)
    assert start <= 0.55 and end >= 0.702 and end - start <= 0.3
    html = charts.dots(rows, "x")
    assert f"<span style=\"left:0.00%\">{start:.2f}</span>" in html and f"below {start:.2f}" in html
    assert f"{start:.2f} to {end:.2f}" in charts.scale_note(rows)
    assert charts.dot_scale([row(0.0, 0.5, 1.0)])[:2] == (0.0, 1.0)


def test_review_rule_is_described_as_it_is(site):
    rule = c.load_config()["review"]
    words = f"fewer than {rule['min_tokens']} words"
    known = f"fewer than {rule['min_known_tokens']} "
    for screen in ("method", "triage"):
        site.open(screen)
        if screen == "triage":
            site.click("sample_clear")
        assert words in site.html and known in site.html and "unfamiliar text" not in site.html


def test_page_keeps_the_same_order_of_parts(site):
    """Styles come first and the side column second, so a page change does not rebuild them."""
    for screen in MENU:
        site.open(screen)
        assert site.at.main.children[0].proto.id.endswith("styles") or "<style>" in site.at.markdown[0].value


def test_track_diagram_has_a_text_version_with_every_score():
    scores = (("plumbing", 0.61), ("civil", 0.2), ("electrical", 0.1), ("mechanical", 0.06), ("carpentry", 0.03))
    html = charts.tracks(scores, parts.names_only("trade"))
    assert "Plumbing 0.61, Civil 0.20, Electrical 0.10, Mechanical 0.06, Carpentry 0.03" in html


def test_landing_diagram_follows_the_prediction():
    names = parts.names_only("trade")
    assert "switches onto the civil track" in charts.yard(names, "Some text", "civil")
    assert "goes to a side track for a person" in charts.yard(names, "Some text", None)
    assert "&lt;b&gt;" in charts.yard(names, "<b>", "civil")


def test_text_on_coloured_charts_stays_readable():
    shades = [charts.mix(colour, part) for colour in charts.TRADE.values() for part in (1, 0.6, 0.36, 0.16)]
    shades += [charts.mix("#A3195B", part / 50) for part in range(51)]
    low = [s for s in shades if charts.contrast(s, charts.ink_on(s)) < 4.5]
    assert not low
