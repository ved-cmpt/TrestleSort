(() => {
  if (window.trestlesort) return;
  window.trestlesort = true;
  const one = (name) => document.querySelector(`.st-key-${name}`);
  const card = () => document.querySelector('[class*="st-key-card_result_"]');
  const set = (node, name, value) => {
    if (node && node.getAttribute(name) !== value) node.setAttribute(name, value);
  };
  const label = () => {
    const nav = one("nav");
    set(nav, "role", "navigation");
    set(nav, "aria-label", "Main");
    for (const item of document.querySelectorAll(".st-key-nav a")) {
      if (item.closest(".st-key-nav_now")) set(item, "aria-current", "page");
      else item.removeAttribute("aria-current");
    }
    set(document.querySelector(".st-key-menu button"), "aria-expanded", String(Boolean(one("side_body_open"))));
    set(one("answer_area"), "aria-live", "polite");
    const field = document.querySelector(".st-key-description textarea");
    const result = card();
    if (!field || !result) return;
    const made = /card_result_\d+/.exec(result.className)[0];
    if (result.dataset.made === made) return;
    result.dataset.made = made;
    result.dataset.text = field.value;
    result.removeAttribute("data-outdated");
  };
  let waiting = false;
  new MutationObserver(() => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; label(); });
  }).observe(document.body, { childList: true, subtree: true });
  document.addEventListener("input", (event) => {
    if (!event.target.closest(".st-key-description")) return;
    const text = event.target.value;
    const count = document.querySelector(".count");
    if (count) count.textContent = `${text.length.toLocaleString("en")} / 1,000`;
    const result = card();
    if (result) result.toggleAttribute("data-outdated", text !== result.dataset.text);
  });
  document.addEventListener("click", (event) => {
    const moves = '[class*="st-key-row_"],.st-key-queue_back,.st-key-next_order,.st-key-skip,.st-key-side,.st-key-tour';
    if (matchMedia("(max-width: 860px)").matches && event.target.closest(moves) && !event.target.closest(".st-key-menu")) {
      const page = document.querySelector('[data-testid="stMain"]');
      if (page) page.scrollTo(0, 0);
    }
  });
  label();
})();
