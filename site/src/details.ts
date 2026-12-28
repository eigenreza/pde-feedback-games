// Building blocks of a "Details" panel, and the formulas inside it.

/**
 * An element that holds a formula. It shows `plain` until the renderer has
 * drawn `tex`, and keeps showing it if the renderer cannot be fetched.
 */
export function formula(tex: string, plain: string, display = false): HTMLElement {
  const holder = document.createElement(display ? "div" : "span");
  holder.className = display ? "formula display" : "formula";
  holder.dataset.tex = tex;
  if (display) {
    holder.dataset.display = "true";
    // On a narrow screen a long formula scrolls sideways, so the keyboard must be able to reach it.
    holder.tabIndex = 0;
    holder.setAttribute("role", "group");
    holder.setAttribute("aria-label", "Formula");
  }
  holder.textContent = plain;
  return holder;
}

/** A paragraph made of text and elements. */
export function paragraph(...parts: (string | Node)[]): HTMLParagraphElement {
  const p = document.createElement("p");
  p.append(...parts);
  return p;
}

/** A list of terms with their descriptions. */
export function definitions(rows: [string, (string | Node)[]][]): HTMLDListElement {
  const list = document.createElement("dl");
  for (const [term, description] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.append(...description);
    list.append(dt, dd);
  }
  return list;
}

/**
 * Draws the formulas of a panel if it is open. The renderer is fetched only
 * then, so a visitor who never opens Details does not wait for it.
 */
export async function renderFormulas(details: HTMLDetailsElement): Promise<void> {
  if (!details.open) return;
  const pending = Array.from(details.querySelectorAll<HTMLElement>("[data-tex]"));
  if (pending.length === 0) return;
  try {
    const { renderFormula } = await import("./formula");
    for (const holder of pending) {
      const tex = holder.dataset.tex;
      if (tex === undefined) continue;
      renderFormula(holder, tex, holder.dataset.display === "true");
      delete holder.dataset.tex;
    }
  } catch {
    // The plain text of each formula stays in place.
  }
}

/** Draws the formulas of a panel each time it is opened. */
export function renderWhenOpened(details: HTMLDetailsElement): void {
  details.addEventListener("toggle", () => void renderFormulas(details));
  void renderFormulas(details);
}
