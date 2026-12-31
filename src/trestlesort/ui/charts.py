"""Charts drawn as SVG or HTML from real numbers. No chart library is loaded.

Trades always appear with their name, because some track colours look alike to
colour-blind readers.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence
from html import escape

TRADE = {"electrical": "#946700", "mechanical": "#2563A8", "plumbing": "#0B7A75", "civil": "#8B4A2B", "carpentry": "#3F7A2E"}
ON_DARK = {"electrical": "#F0BE4A", "mechanical": "#8DBDF2", "plumbing": "#4FC4BC", "civil": "#D99A78", "carpentry": "#93CC7E"}
INK, MUTE, RAIL, FAINT, PLUM, WARN = "#231A28", "#635A69", "#CFC7D6", "#ECE8F0", "#2A1631", "#8A3B00"


# The signature: one line in, one track per trade


def tracks(scores: Sequence[tuple[str, float]], names: Mapping[str, str]) -> str:
    """Tracks from highest to lowest score. The length of each line is its score."""
    spoken = ", ".join(f"{names[k]} {v:.2f}" for k, v in scores)
    label = f"Trade scores from highest to lowest: {spoken}"
    wide = _tracks(scores, names, label, "wide", width=560, start=80, length=290, text=388, size=16, step=40)
    slim = _tracks(scores, names, label, "slim", width=330, start=44, length=138, text=196, size=15, step=36)
    return f'<div class="tracks">{wide}{slim}</div>'


def _tracks(scores: Sequence[tuple[str, float]], names: Mapping[str, str], label: str, kind: str, *, width: int, start: int, length: int, text: int, size: int, step: int) -> str:
    height = len(scores) * step + 10
    middle = height / 2
    back, front = "", ""
    for i, (trade, score) in enumerate(scores):
        y, end, colour, top = 25 + i * step, start + max(0.0, min(1.0, score)) * length, TRADE[trade], i == 0
        bend = f'<path d="M8 {middle}C{start / 2} {middle} {start / 2} {y} {start} {y}" fill="none" stroke="{colour if top else RAIL}" stroke-width="{7 if top else 3}"/>'
        line = (
            f'<path d="M{start} {y}H{start + length}" stroke="{FAINT}" stroke-width="3"/>'
            f'<path d="M{start} {y}H{end:.1f}" stroke="{colour}" stroke-width="{9 if top else 5}" stroke-linecap="round"/>'
            f'<circle cx="{end:.1f}" cy="{y}" r="{9 if top else 6}" fill="#fff" stroke="{colour}" stroke-width="4"/>'
            f'<text x="{text}" y="{y + 5}" fill="{INK}" font-weight="{800 if top else 400}">{names[trade]}</text>'
            f'<text x="{width - 4}" y="{y + 5}" text-anchor="end" fill="{MUTE}">{score:.2f}</text>'
        )
        if top:
            front = bend + line
        else:
            back += bend + line
    return f'<svg class="{kind}" viewBox="0 0 {width} {height}" width="100%" style="max-width:720px{";display:none" if kind == "slim" else ""}" role="img" aria-label="{label}" font-size="{size}">{back}{front}</svg>'


def idle(names: Mapping[str, str], person: bool = False) -> str:
    """Unlit tracks: nothing suggested yet, or the order goes to a person."""
    label = "No track is lit. The order goes to a person." if person else "Five unlit tracks, one for each trade"
    out = ""
    for kind, width, start, end, text, size, step in (("wide", 560, 110, 400, 420, 16, 34), ("slim", 330, 60, 190, 206, 15, 32)):
        count = len(names) + (1 if person else 0)
        height = count * step + 14
        middle = 20 + (len(names) - 1) * step / 2
        body = ""
        for i, name in enumerate(names.values()):
            y = 20 + i * step
            body += (
                f'<path d="M10 {middle}C{start * 0.6} {middle} {start * 0.5} {y} {start} {y}H{end}" fill="none" stroke="{RAIL if not person else FAINT}" stroke-width="3"/>'
                f'<circle cx="{end}" cy="{y}" r="6" fill="#fff" stroke="{RAIL}" stroke-width="3"/>'
                f'<text x="{text}" y="{y + 5}" fill="{MUTE}">{name}</text>'
            )
        if person:
            y = 20 + len(names) * step
            body += (
                f'<path d="M10 {middle}C10 {y} {start * 0.4} {y} {start} {y}H{end}" fill="none" stroke="{WARN}" stroke-width="5" stroke-dasharray="2 11" stroke-linecap="round"/>'
                f'<circle cx="{end}" cy="{y}" r="8" fill="#fff" stroke="{WARN}" stroke-width="4"/>'
                f'<text x="{text}" y="{y + 5}" fill="{INK}" font-weight="800">A person</text>'
            )
        body += f'<circle cx="10" cy="{middle}" r="7" fill="{WARN if person else MUTE}"/>'
        out += f'<svg class="{kind}" viewBox="0 0 {width} {height}" width="100%" style="max-width:720px{";display:none" if kind == "slim" else ""}" role="img" aria-label="{label}" font-size="{size}">{body}</svg>'
    return f'<div class="tracks">{out}</div>'


def yard(names: Mapping[str, str], text: str | None = None, lead: str | None = None) -> str:
    """The landing diagram. ``lead`` is the trade the model gave ``text``; None sends it to a person."""
    return _yard_wide(names, text, lead) + _yard_phone(names, text, lead)


def _story(text: str | None, lead: str | None, names: Mapping[str, str]) -> str:
    if text is None:
        return "One line splits into a track for each trade. Unclear orders go to a side track for a person."
    goes = f"switches onto the {names[lead].lower()} track" if lead else "goes to a side track for a person"
    return f"A work order moves along one line and {goes}. Unclear orders go to a person."


def _card_lines(text: str | None, width: int, most: int) -> list[str]:
    return textwrap.wrap(" ".join((text or "Describe the work in a sentence or two.").split()), width, max_lines=most, placeholder=" …")


def _yard_wide(names: Mapping[str, str], text: str | None, lead: str | None) -> str:
    rails, stops, active = "", "", ""
    for i, (trade, name) in enumerate(names.items()):
        y, colour, lit = 50 + i * 75, ON_DARK[trade], trade == lead
        path = f"C560 200 600 {y} 760 {y}H1080" if y != 200 else "H1080"
        if lit:
            active = f"M250 200H430{path}"
            stops += f'<circle cx="1080" cy="{y}" r="13" fill="#fff" stroke="{colour}" stroke-width="7"/><text x="1106" y="{y + 8}" font-size="26" font-weight="800">{name}</text>'
        else:
            rails += f'<path stroke="{colour}" d="M430 200{path}"/>'
            stops += f'<circle cx="1080" cy="{y}" r="9" fill="{PLUM}" stroke="{colour}" stroke-width="5"/><text x="1106" y="{y + 7}">{name}</text>'
    side = "M250 200C300 200 270 350 340 350H372"
    person = text is not None and lead is None
    moving = active or (side if person else "")
    colour = ON_DARK[lead] if lead else "#FFC78A"
    lit_path = f'<path fill="none" stroke="{colour}" stroke-width="12" stroke-linecap="round" d="{active}"/>' if active else '<path fill="none" stroke="#CDBDD4" stroke-width="6" d="M250 200H430"/>'
    runner = f"<circle class=\"run\" r=\"13\" fill=\"#fff\" stroke=\"{colour}\" stroke-width=\"6\" style=\"offset-path:path('{moving}')\"/>" if moving else ""
    lines = _card_lines(text, 29, 4)
    top = 200 - (46 + 23 * len(lines)) / 2
    words = "".join(f'<tspan x="20" y="{top + 55 + 23 * i:.0f}">{escape(line)}</tspan>' for i, line in enumerate(lines))
    return (
        f'<svg class="yard" viewBox="0 0 1280 400" width="100%" role="img" aria-label="{_story(text, lead, names)}">'
        f'<g fill="none" stroke-linecap="round" stroke-width="5" opacity=".62">{rails}</g>'
        f'<path fill="none" stroke="{"#FFC78A" if person else "#CDBDD4"}" stroke-width="{6 if person else 3}" stroke-dasharray="3 10" stroke-linecap="round" d="{side}"/>'
        f"{lit_path}{runner}"
        f'<rect x="0" y="{top:.0f}" width="292" height="{46 + 23 * len(lines)}" rx="12" fill="#fff"/>'
        f'<text x="20" y="{top + 29:.0f}" font-size="15" fill="{MUTE}" font-weight="600">Work order</text><text font-size="18" fill="{INK}">{words}</text>'
        f'<g font-size="21" fill="#fff" font-weight="600">{stops}<text x="388" y="346" font-size="18" fill="#DDD0E3">Unclear?</text><text x="388" y="369" font-size="18" fill="#DDD0E3">A person decides</text></g></svg>'
    )


def _yard_phone(names: Mapping[str, str], text: str | None, lead: str | None) -> str:
    lines = _card_lines(text, 37, 3)
    card = 46 + 23 * len(lines)
    rails, stops, active = "", "", ""
    for i, (trade, name) in enumerate(names.items()):
        y, colour, lit = card + 43 + i * 50, ON_DARK[trade], trade == lead
        path = f"M40 {card}V{y - 28}Q40 {y} 80 {y}H200"
        if lit:
            active = f'<path fill="none" stroke="{colour}" stroke-width="10" d="{path}"/><circle cx="204" cy="{y}" r="10" fill="#fff" stroke="{colour}" stroke-width="6"/>'
        else:
            rails += f'<path stroke="{colour}" d="{path}"/>'
        stops += f'<text x="226" y="{y + 7}" font-weight="{800 if lit else 600}">{name}</text>'
    low = card + 43 + len(names) * 50 - 12
    person = text is not None and lead is None
    words = "".join(f'<tspan x="16" y="{52 + 23 * i}">{escape(line)}</tspan>' for i, line in enumerate(lines))
    return (
        f'<svg class="yardm" viewBox="0 0 350 {low + 20}" width="100%" style="max-width:440px;display:none" role="img" aria-label="{_story(text, lead, names)}">'
        f'<rect width="350" height="{card}" rx="12" fill="#fff"/><text x="16" y="28" font-size="14" fill="{MUTE}" font-weight="600">Work order</text><text font-size="17" fill="{INK}">{words}</text>'
        f'<g fill="none" stroke-width="4" opacity=".7">{rails}</g>'
        f'<path fill="none" stroke="{"#FFC78A" if person else "#CDBDD4"}" stroke-width="{5 if person else 3}" stroke-dasharray="3 9" stroke-linecap="round" d="M20 {card}V{low - 24}Q20 {low} 60 {low}H92"/>'
        f'{active}<g font-size="19" fill="#fff" font-weight="600">{stops}<text x="104" y="{low + 6}" font-size="16" fill="#DDD0E3">Unclear? A person decides</text></g></svg>'
    )


# Comparisons


def dot_scale(rows: Sequence[Mapping[str, object]]) -> tuple[float, float, float]:
    """Start, end and step of a scale that fits the models. The baseline may lie outside it."""
    kept = [r for r in rows if r["kind"] != "baseline"] or list(rows)
    low, high = min(float(r["low"]) for r in kept), max(float(r["high"]) for r in kept)
    for step in (5, 10, 20):
        start, end = math.floor(round(100 * low / step, 6)) * step, math.ceil(round(100 * high / step, 6)) * step
        end = max(end, start + step)
        if end <= 100 and end - start <= 4 * step:
            return start / 100, end / 100, step / 100
    return 0.0, 1.0, 0.25


def scale_note(rows: Sequence[Mapping[str, object]]) -> str:
    start, end, _ = dot_scale(rows)
    return f"The scale runs from {start:.2f} to {end:.2f}." if (start, end) != (0.0, 1.0) else ""


def dots(rows: Sequence[Mapping[str, object]], label: str) -> str:
    """One row per model: a dot for the mean, a bar from the lowest to the highest fold.

    Each row: name, note, low, mean, high (0 to 1) and kind (selected, baseline or other).
    """
    start, end, step = dot_scale(rows)
    marks = [start + step * i for i in range(round((end - start) / step) + 1)]

    def at(value: float) -> float:
        return 100 * (value - start) / (end - start)

    ticks = "".join(f'<i style="left:{at(t):.2f}%"></i>' for t in marks)
    scale = "".join(f'<span style="left:{at(t):.2f}%">{t:.2f}</span>' for t in marks)
    body = ""
    for row in rows:
        low, mean, high = (float(row[k]) for k in ("low", "mean", "high"))
        badge = {"selected": '<em class="pick">Selected</em>', "baseline": "<em>Baseline</em>"}.get(str(row["kind"]), "")
        if mean < start:
            shape = f'<q>← below {start:.2f}</q>'
        else:
            shape = f'<u style="left:{at(low):.2f}%;width:{at(high) - at(low):.2f}%"></u><s style="left:{at(mean):.2f}%"></s>'
        body += (
            f'<div class="dot-row {row["kind"]}" role="listitem" title="{row["name"]}, {row["note"]}: mean {mean:.3f}, from {low:.3f} to {high:.3f}">'
            f'<div class="who-row"><b>{row["name"]}</b><small>{row["note"]}</small>{badge}</div>'
            f'<div class="dot-track">{ticks}{shape}</div>'
            f'<div class="val">{mean:.2f}</div></div>'
        )
    return f'<div class="dots" role="list" aria-label="{label}">{body}<div class="dot-row scale" aria-hidden="true"><div></div><div class="dot-track">{scale}</div><div></div></div></div>'


def bars(items: Sequence[tuple[str, int, str]], unit: str, label: str) -> str:
    """Horizontal bars with the count beside each one."""
    most = max([n for _, n, _ in items] + [1])
    body = "".join(
        f'<div class="bar-row" role="listitem"><span>{name}</span><div><i style="width:{100 * n / most:.1f}%;background:{colour}"></i></div><b>{n:,}</b><span class="hide"> {unit}</span></div>'
        for name, n, colour in items
    )
    return f'<div class="bars" role="list" aria-label="{label}">{body}</div>'


def stacks(rows: Sequence[tuple[str, str, Sequence[tuple[str, int]]]], label: str) -> str:
    """Issue types inside each trade. Shade runs from dark to light in the same order in every row."""
    body = ""
    most = max([sum(n for _, n in parts) for _, _, parts in rows] + [1])
    for trade, name, parts in rows:
        cells = ""
        for (part, n), strength in zip(parts, (1, 0.6, 0.36, 0.16), strict=True):
            if n:
                shade = mix(TRADE[trade], strength)
                cells += f'<span title="{name}, {part.lower()}: {n:,}" style="flex:{n} 1 0;background:{shade};color:{ink_on(shade)}"><small>{part}</small>{n:,}</span>'
        width = 100 * sum(n for _, n in parts) / most
        body += f'<div class="stack-row" role="listitem"><span class="tag" style="--c:{TRADE[trade]}">{name}</span><div style="width:{width:.1f}%">{cells}</div></div>'
    return f'<div class="stacks" role="list" aria-label="{label}">{body}</div>'


def histogram(bins: Sequence[Mapping[str, int]], label: str) -> str:
    most = max([b["rows"] for b in bins] + [1])
    body = "".join(
        f'<div role="listitem" title="{b["low"]} to {b["high"]} words: {b["rows"]:,} orders"><b>{b["rows"]:,}</b><i style="--share:{b["rows"] / most:.4f}"></i><span>{b["low"]}<em>–{b["high"]}</em></span></div>'
        for b in bins
    )
    return f'<div class="hist" role="list" aria-label="{label}">{body}</div><p class="axis">Words in the description</p>'


def curve(points: Sequence[Mapping[str, float]], label: str) -> str:
    """Mean score against the number of development families, with a band of one standard deviation."""
    left, right, top, bottom = 44, 446, 14, 170
    most = max(p["families"] for p in points)

    def x(p: Mapping[str, float]) -> float:
        return left + (right - left) * p["families"] / most

    def y(value: float) -> float:
        return bottom - (bottom - top) * max(0.0, min(1.0, value))

    grid = "".join(
        f'<path d="M{left} {y(t):.1f}H{right}" stroke="{FAINT}"/><text x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>' for t in (0, 0.5, 1)
    )
    upper = [f"{x(p):.1f} {y(p['macro_f1_mean'] + p['macro_f1_std']):.1f}" for p in points]
    lower = [f"{x(p):.1f} {y(p['macro_f1_mean'] - p['macro_f1_std']):.1f}" for p in reversed(points)]
    line = "L".join(f"{x(p):.1f} {y(p['macro_f1_mean']):.1f}" for p in points)
    marks = ""
    for i, p in enumerate(points):
        ends = i in (0, len(points) - 1)
        marks += f'<circle cx="{x(p):.1f}" cy="{y(p["macro_f1_mean"]):.1f}" r="5" fill="#A3195B" stroke="#fff" stroke-width="2"><title>{p["families"]:,} families: {p["macro_f1_mean"]:.3f}</title></circle>'
        marks += f'<text x="{x(p):.1f}" y="{bottom + 20}" text-anchor="middle">{p["families"]:,}</text>'
        if ends:
            anchor = "end" if i else "middle"
            marks += f'<text x="{x(p):.1f}" y="{y(p["macro_f1_mean"]) + 26:.1f}" text-anchor="{anchor}" fill="{INK}" font-weight="600">{p["macro_f1_mean"]:.2f}</text>'
    return (
        f'<svg class="curve" viewBox="0 0 460 214" width="100%" role="img" aria-label="{label}" font-size="13" fill="{MUTE}">{grid}'
        f'<path d="M{"L".join(upper + lower)}Z" fill="#F3D6E3"/><path d="M{line}" fill="none" stroke="#A3195B" stroke-width="2"/>{marks}'
        f'<text x="{(left + right) / 2}" y="{bottom + 40}" text-anchor="middle">Development families</text></svg>'
    )


def mix(colour: str, strength: float) -> str:
    """``colour`` over white. Solid, so text on top keeps a known contrast."""
    parts = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 + (p - 255) * strength):02X}" for p in parts)


def contrast(a: str, b: str) -> float:
    def light(colour: str) -> float:
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [p / 12.92 if p <= 0.03928 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    high, low = sorted((light(a), light(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def ink_on(background: str) -> str:
    return max(("#FFFFFF", "#0B050E"), key=lambda ink: contrast(ink, background))
