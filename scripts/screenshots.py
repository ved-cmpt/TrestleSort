"""Take the pictures used in the README and docs from the running app.

python scripts/screenshots.py --url http://localhost:8501 --out docs/images
python scripts/screenshots.py --url http://localhost:8501 --out runs/shots --all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

SIZES = {"desktop": (1440, 900), "tablet": (768, 1024), "phone": (390, 844)}
SCREENS = ("home", "triage", "queue", "data", "models", "method")
PUBLISHED = {("home", "desktop"), ("triage", "desktop"), ("queue", "desktop"), ("models", "desktop"), ("triage", "phone")}


def settle(page: Page) -> None:
    page.wait_for_selector("h1", timeout=20_000)
    page.wait_for_function("!document.querySelector('[data-testid=\"stApp\"][data-test-script-state=\"running\"]')")
    page.wait_for_timeout(700)


def open_screen(page: Page, url: str, screen: str) -> None:
    page.goto(url if screen == "home" else f"{url}/{screen}")
    settle(page)
    if screen == "triage":
        page.locator('[class*="st-key-sample_return"] button').first.click()
        settle(page)
        if not page.locator(".st-key-result svg[role=img]:visible").count():
            page.locator(".st-key-suggest button").click()
        page.wait_for_selector(".st-key-result svg[role=img]:visible")
        settle(page)


def shoot(size: str, url: str, out: Path, everything: bool) -> None:
    wanted = [s for s in SCREENS if everything or (s, size) in PUBLISHED]
    if not wanted:
        return
    width, height = SIZES[size]
    with sync_playwright() as play:
        browser = play.chromium.launch()
        page = browser.new_context(viewport={"width": width, "height": height}, reduced_motion="reduce").new_page()
        for screen in wanted:
            open_screen(page, url, screen)
            if everything:  # the page scrolls inside the app, so grow the window to its content
                full = page.evaluate("Math.max(...[...document.querySelectorAll('.stMain, .stMainBlockContainer')].map(e => e.scrollHeight))")
                page.set_viewport_size({"width": width, "height": min(int(full), 6000)})
                page.wait_for_timeout(400)
            page.screenshot(path=out / f"{screen}-{size}.png")
            page.set_viewport_size({"width": width, "height": height})
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="every screen at every size, full height")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(SIZES)) as pool:  # one browser per size, at the same time
        list(pool.map(lambda size: shoot(size, args.url.rstrip("/"), args.out, args.all), SIZES))


if __name__ == "__main__":
    main()
