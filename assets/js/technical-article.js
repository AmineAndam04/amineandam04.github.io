// Keep the article's text and indentation intact when adding line numbers.
function articleLines(node) {
  if (node.nodeType === Node.TEXT_NODE) {
    return node.textContent.split("\n").map((text) => document.createTextNode(text));
  }
  const lines = [document.createDocumentFragment()];
  node.childNodes.forEach((child) => {
    articleLines(child).forEach((part, index) => {
      if (index > 0) lines.push(document.createDocumentFragment());
      lines[lines.length - 1].append(part);
    });
  });
  if (node.nodeType !== Node.ELEMENT_NODE || node.tagName === "CODE") return lines;
  return lines.map((line) => {
    const element = node.cloneNode(false);
    element.append(line);
    return element;
  });
}

const article = document.querySelector(".article-content");

// Distill's equations have their own styles inside a shadow root.
customElements.whenDefined("d-math").then(() => {
  article.querySelectorAll("d-math").forEach((math) => {
    const style = document.createElement("style");
    style.textContent = "span.katex { color: var(--article-ink); } span.katex .fbox { border-color: var(--article-ink) !important; }";
    math.shadowRoot?.append(style);
  });
});

const visualLanguages = new Set(["echarts", "chartjs", "mermaid", "diff2html", "geojson", "plotly", "vega_lite", "typograms"]);
article.querySelectorAll("pre > code").forEach((code) => {
  const languageElement = code.closest('[class*="language-"]');
  const language = [...(languageElement?.classList || [])].find((name) => name.startsWith("language-"))?.slice(9) || code.dataset.lang || "text";
  if (visualLanguages.has(language)) return;
  const pre = code.parentElement;
  let pane = pre.closest(".article-code-pane");
  if (!pane) {
    const block = pre.closest("div.highlighter-rouge, figure.highlight") || pre;
    pane = document.createElement("div");
    pane.className = "article-code-pane";
    block.before(pane);
    pane.append(block);
  }
  const original = code.textContent.replace(/\n$/, "");
  const toolbar = document.createElement("div");
  toolbar.className = "article-code-toolbar";
  const label = document.createElement("span");
  label.textContent = pane.dataset.codeLabel || ({ python: "Python", text: "Output", bash: "Shell" }[language] ?? language);
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Copy";
  button.setAttribute("aria-label", `Copy ${label.textContent}`);
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(original);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Select code to copy";
    }
    setTimeout(() => (button.textContent = "Copy"), 2000);
  });
  toolbar.append(label, button);
  pane.prepend(toolbar);
  const lines = articleLines(code);
  if (lines.length > 1 && lines.at(-1).textContent === "") lines.pop();
  const added = new Set((pane.dataset.addedLines || "").split(",").map(Number));
  code.replaceChildren();
  lines.forEach((line, index) => {
    const span = document.createElement("span");
    span.className = `article-code-line${added.has(index + 1) ? " is-added" : ""}`;
    span.dataset.lineNumber = index + 1;
    span.append(line);
    code.append(span);
  });
  pre.tabIndex = 0;
  pre.setAttribute("aria-label", `${label.textContent}, scroll to read code`);
});

// Align matching source lines. Ignore indentation changes caused by new scopes.
function alignArticleCode(before, after) {
  const left = before.map((line) => line.textContent.trim());
  const right = after.map((line) => line.textContent.trim());
  const lengths = Array.from({ length: left.length + 1 }, () => new Uint32Array(right.length + 1));
  for (let i = left.length - 1; i >= 0; i--) {
    for (let j = right.length - 1; j >= 0; j--) {
      lengths[i][j] = left[i] === right[j] ? lengths[i + 1][j + 1] + 1 : Math.max(lengths[i + 1][j], lengths[i][j + 1]);
    }
  }
  const rows = [];
  let removed = [];
  let added = [];
  const flush = () => {
    for (let index = 0; index < Math.max(removed.length, added.length); index++) {
      rows.push({ before: removed[index], after: added[index], changed: true });
    }
    removed = [];
    added = [];
  };
  let i = 0;
  let j = 0;
  while (i < left.length || j < right.length) {
    if (i < left.length && j < right.length && left[i] === right[j]) {
      flush();
      rows.push({ before: before[i++], after: after[j++], changed: false });
    } else if (i < left.length && (j === right.length || lengths[i + 1][j] >= lengths[i][j + 1])) {
      removed.push(before[i++]);
    } else {
      added.push(after[j++]);
    }
  }
  flush();
  return rows;
}

article.querySelectorAll(".article-comparison").forEach((comparison) => {
  const panes = [...comparison.querySelectorAll(":scope > .article-code-pane")];
  if (panes.length !== 2) return;
  const codes = panes.map((pane) => pane.querySelector("pre > code"));
  if (codes.some((code) => !code)) return;
  const sourceLines = codes.map((code) => [...code.querySelectorAll(".article-code-line")]);
  const rows = alignArticleCode(...sourceLines);
  const fragments = codes.map(() => document.createDocumentFragment());
  rows.forEach((row) => {
    [row.before, row.after].forEach((sourceLine, side) => {
      const line = sourceLine || document.createElement("span");
      line.classList.remove("is-added", "is-removed");
      if (!sourceLine) {
        line.className = "article-code-line is-gap";
        line.setAttribute("aria-hidden", "true");
      } else if (row.changed) line.classList.add(side === 0 ? "is-removed" : "is-added");
      fragments[side].append(line);
    });
  });
  codes.forEach((code, side) => code.replaceChildren(fragments[side]));
  comparison.classList.add("is-aligned");

  // Ignore the scroll events generated by updating the other panel.
  const scrollers = panes.map((pane) => pane.querySelector("pre"));
  const expected = new WeakMap();
  scrollers.forEach((scroller) => {
    scroller.addEventListener("scroll", () => {
      const pending = expected.get(scroller);
      expected.delete(scroller);
      if (pending && Math.abs(scroller.scrollTop - pending.top) < 1 && Math.abs(scroller.scrollLeft - pending.left) < 1) return;
      scrollers.forEach((other) => {
        if (other === scroller) return;
        const top = Math.min(scroller.scrollTop, other.scrollHeight - other.clientHeight);
        const left = Math.min(scroller.scrollLeft, other.scrollWidth - other.clientWidth);
        if (Math.abs(other.scrollTop - top) < 1 && Math.abs(other.scrollLeft - left) < 1) return;
        other.scrollTop = top;
        other.scrollLeft = left;
        expected.set(other, { top: other.scrollTop, left: other.scrollLeft });
      });
    });
  });
});

article.querySelectorAll("table").forEach((table) => {
  if (table.closest(".highlight")) return;
  let wrapper = table.parentElement;
  if (!wrapper.matches("[role='region'], .article-table")) {
    wrapper = document.createElement("div");
    table.before(wrapper);
    wrapper.append(table);
  }
  wrapper.classList.add("article-table");
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  if (!wrapper.hasAttribute("aria-label")) wrapper.setAttribute("aria-label", "Table, scroll to read all columns");
});

// Derive navigation from the actual headings, including newly written sections.
const groups = [];
article.querySelectorAll(":scope > h2[id], :scope > h3[id]").forEach((heading) => {
  if (heading.tagName === "H2") groups.push({ heading, children: [] });
  else if (groups.length) groups.at(-1).children.push(heading);
});
function headingLink(heading) {
  const a = document.createElement("a");
  a.href = `#${heading.id}`;
  a.textContent = heading.dataset.tocText || heading.textContent;
  return a;
}
function subsectionList(children, className) {
  const list = document.createElement("ul");
  list.className = className;
  children.forEach((heading) => {
    const item = document.createElement("li");
    item.append(headingLink(heading));
    list.append(item);
  });
  return list;
}
const desktop = document.querySelector(".contents-desktop");
const mobile = document.querySelector(".contents-mobile-links");
desktop.replaceChildren();
mobile.replaceChildren();
groups.forEach(({ heading, children }) => {
  const item = document.createElement("li");
  if (children.length) {
    const details = document.createElement("details");
    details.className = "contents-section";
    const summary = document.createElement("summary");
    const arrow = document.createElement("span");
    arrow.className = "contents-arrow";
    arrow.textContent = "⌄";
    arrow.setAttribute("aria-hidden", "true");
    summary.append(headingLink(heading), arrow);
    details.append(summary, subsectionList(children, "contents-subsections"));
    item.append(details);
  } else item.append(headingLink(heading));
  desktop.append(item);
  const mobileItem = document.createElement("li");
  mobileItem.append(headingLink(heading));
  if (children.length) mobileItem.append(subsectionList(children, ""));
  mobile.append(mobileItem);
});

const contents = document.querySelector(".article-contents");
const menus = [...contents.querySelectorAll("details")];
function closeMenus(except) {
  menus.forEach((menu) => {
    if (menu !== except) menu.open = false;
  });
}
contents.querySelectorAll(".contents-section").forEach((menu) => {
  menu.addEventListener("mouseenter", () => {
    if (!matchMedia("(hover: hover)").matches) return;
    closeMenus(menu);
    menu.open = true;
  });
  menu.addEventListener("mouseleave", () => {
    if (!menu.contains(document.activeElement)) menu.open = false;
  });
  menu.addEventListener("focusin", (event) => {
    if (event.target === menu.querySelector("summary")) return;
    closeMenus(menu);
    menu.open = true;
  });
  menu.addEventListener("focusout", (event) => {
    if (!menu.contains(event.relatedTarget)) menu.open = false;
  });
  menu.addEventListener("toggle", () => {
    if (!menu.open) return;
    const list = menu.querySelector(".contents-subsections");
    menu.classList.remove("align-end");
    if (list.getBoundingClientRect().right > innerWidth - 16) menu.classList.add("align-end");
  });
});
contents.addEventListener("click", (event) => {
  if (event.target.closest("a")) closeMenus();
});
document.addEventListener("pointerdown", (event) => {
  if (!contents.contains(event.target)) closeMenus();
});
contents.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const menu = event.target.closest("details[open]");
  if (!menu) return;
  menu.querySelector("summary").focus();
  closeMenus();
});

const navbar = document.querySelector("#navbar");
function measureNavigation() {
  const height = navbar && ["fixed", "sticky"].includes(getComputedStyle(navbar).position) ? navbar.getBoundingClientRect().height : 0;
  document.body.style.setProperty("--site-header-height", `${height}px`);
  document.body.style.setProperty("--contents-height", `${contents.getBoundingClientRect().height}px`);
}
const resizeObserver = new ResizeObserver(measureNavigation);
resizeObserver.observe(contents);
if (navbar) resizeObserver.observe(navbar);
measureNavigation();

const headings = groups.flatMap(({ heading, children }) => [heading, ...children]);
const links = [...contents.querySelectorAll("a")];
const headingObserver = new IntersectionObserver(
  (entries) => {
    const visible = entries.find((entry) => entry.isIntersecting);
    if (!visible) return;
    links.forEach((link) => {
      if (link.hash === `#${visible.target.id}`) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  },
  { rootMargin: "-25% 0px -60% 0px" }
);
headings.forEach((heading) => headingObserver.observe(heading));
