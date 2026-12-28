// Small pieces that the pages Compare, How it is computed and Results share:
// loading a data file with a way to retry, a group of options, a table.

export function element<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

/**
 * Fetches a data file of the site and hands it to `show`. If the file cannot
 * be read, the notice of the page appears, and its button tries again.
 */
export function loadData<T>(name: string, show: (data: T) => void): void {
  const error = element("load-error");
  const attempt = async () => {
    let data: T;
    try {
      const response = await fetch(`./data/${name}`);
      if (!response.ok) throw new Error("data file missing");
      data = (await response.json()) as T;
    } catch {
      error.hidden = false;
      return;
    }
    error.hidden = true;
    show(data);
  };
  element("retry").addEventListener("click", () => void attempt());
  void attempt();
}

/** One choice of a group of options: a radio button inside its label. */
export function option(group: string, value: string, text: string, checked: boolean, onChoose: () => void): HTMLLabelElement {
  const label = document.createElement("label");
  const input = document.createElement("input");
  input.type = "radio";
  input.name = group;
  input.value = value;
  input.id = `${group}-${value}`;
  input.checked = checked;
  input.addEventListener("change", () => input.checked && onChoose());
  label.append(input, document.createTextNode(text));
  return label;
}

/**
 * A table inside a holder that scrolls sideways on a narrow screen. Cells
 * may be text or elements. The first cell of each row is its header.
 */
export function numbersTable(name: string, head: (string | Node)[], rows: (string | Node)[][], caption?: string): HTMLElement {
  const holder = document.createElement("div");
  holder.className = "numbers";
  // The keyboard must be able to reach a table that scrolls.
  holder.tabIndex = 0;
  holder.setAttribute("role", "group");
  holder.setAttribute("aria-label", `Table: ${name}`);
  const table = document.createElement("table");
  const top = table.createTHead().insertRow();
  for (const cell of head) {
    const th = document.createElement("th");
    th.scope = "col";
    th.append(cell);
    top.append(th);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((cell, index) => {
      const node = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) (node as HTMLTableCellElement).scope = "row";
      node.append(cell);
      tr.append(node);
    });
  }
  holder.append(table);
  if (caption) {
    // Outside the table, so that the note keeps the width of the page when the table scrolls.
    const note = document.createElement("p");
    note.className = "numbers-note";
    note.textContent = caption;
    holder.append(note);
  }
  return holder;
}

/** Whether the visitor asked the system for less motion. */
export function reducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
