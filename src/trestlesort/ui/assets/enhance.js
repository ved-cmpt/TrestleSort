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
    for (const box of document.querySelectorAll(boxes)) edges(box);
    reveal();
    const field = document.querySelector(".st-key-description textarea");
    const result = card();
    if (!field || !result) return;
    const made = /card_result_\d+/.exec(result.className)[0];
    if (result.dataset.made === made) return;
    result.dataset.made = made;
    result.dataset.text = field.value;
    result.removeAttribute("data-outdated");
  };
  // A box that has more to show gets a faded edge, and the matrix can then be scrolled by keyboard.
  const boxes = ".scroll, .st-key-matrix, .st-key-queue_detail";
  const edges = (box) => {
    const right = box.scrollWidth - box.clientWidth - box.scrollLeft > 2;
    const down = box.scrollHeight - box.clientHeight - box.scrollTop > 2;
    const more = [right && "right", down && "down"].filter(Boolean).join(" ");
    if (more) set(box, "data-more", more);
    else box.removeAttribute("data-more");
    if (box.matches(".st-key-matrix") && box.scrollWidth > box.clientWidth + 2) {
      set(box, "tabindex", "0");
      set(box, "role", "region");
      set(box, "aria-label", "Table of true and predicted labels");
    }
  };
  // On a phone the answer is below the button, so go there once it has arrived.
  const small = () => matchMedia("(max-width: 860px)").matches;
  const glide = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");
  let asked = null;
  let again = 0;
  const reveal = () => {
    if (asked === null) return;
    const now = card()?.className.match(/card_result_\d+/)?.[0];
    if ((now && now !== asked) || document.querySelector(".st-key-result_empty .flag")) {
      asked = null;
      const there = () => one("answer_area")?.scrollIntoView({ behavior: glide(), block: "start" });
      there();
      clearTimeout(again);
      again = setTimeout(there, 450);  // the parts above may still change height
    }
  };
  let waiting = false;
  new MutationObserver(() => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; label(); });
  }).observe(document.body, { childList: true, subtree: true });
  const say = (text, id = "cut") => {
    const line = document.getElementById(id);
    if (line && line.textContent !== text) line.textContent = text;
  };
  // Runs before the field's own handler, which ignores a text that is too long.
  document.addEventListener("input", (event) => {
    const field = event.target;
    const comment = Boolean(field.closest(".st-key-review_comment"));
    if (!comment && !field.closest(".st-key-description")) return;
    const limit = comment ? 300 : 1000;
    const long = field.value.length > limit;
    if (long) {
      const at = Math.min(field.selectionStart, limit);
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(field, field.value.slice(0, limit));
      field.setSelectionRange(at, at);
    }
    say(long ? `The text was too long. Only the first ${limit.toLocaleString("en")} characters are kept.` : "", comment ? "cut_comment" : "cut");
    if (comment) return;
    const text = field.value;
    const count = document.querySelector(".count");
    if (count) count.textContent = `${text.length.toLocaleString("en")} / 1,000`;
    const result = card();
    if (result) result.toggleAttribute("data-outdated", text !== result.dataset.text);
  }, true);
  document.addEventListener("scroll", (event) => {
    if (event.target.matches?.(boxes)) edges(event.target);
  }, true);
  addEventListener("resize", () => label());
  document.addEventListener("click", (event) => {
    if (event.target.closest(".st-key-clear, .st-key-samples, .st-key-reset")) say("");
    asked = null;
    clearTimeout(again);
    if (small() && event.target.closest(".st-key-suggest button, .st-key-samples button, .st-key-guided_demo button, .st-key-tour_next button, .st-key-tour_back button")) {
      asked = card()?.className.match(/card_result_\d+/)?.[0] ?? "";
    }
    if (event.target.closest(".st-key-pager button")) one("queue_list").scrollIntoView({ behavior: "auto", block: "start" });
    const moves = '[class*="st-key-row_"],.st-key-queue_back,.st-key-next_order,.st-key-skip,.st-key-side,.st-key-tour';
    if (small() && event.target.closest(moves) && !event.target.closest(".st-key-menu")) {
      const page = document.querySelector('[data-testid="stMain"]');
      if (page) page.scrollTo(0, 0);
    }
  });
  label();
})();
