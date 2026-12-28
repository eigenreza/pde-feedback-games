// The diagram of the About page: four boxes in a row, or in a column on a
// narrow screen, joined by arrows. Each box is a button that opens its
// explanation.

const SVG = "http://www.w3.org/2000/svg";

/** Below this width of the window the boxes are stacked. */
const NARROW = "(max-width: 760px)";

interface Layout {
  width: number;
  height: number;
  box: { width: number; height: number };
  /** Top left corner of box number i. */
  corner(i: number): { x: number; y: number };
  vertical: boolean;
}

function layoutFor(vertical: boolean, count: number): Layout {
  if (vertical) {
    const box = { width: 312, height: 60 };
    const pitch = box.height + 36;
    return { width: 320, height: 8 + count * pitch - 36, box, corner: (i) => ({ x: 4, y: 4 + i * pitch }), vertical };
  }
  const box = { width: 200, height: 72 };
  const pitch = box.width + 44;
  return { width: 8 + count * pitch - 44, height: 80, box, corner: (i) => ({ x: 4 + i * pitch, y: 4 }), vertical };
}

function node<K extends keyof SVGElementTagNameMap>(name: K, attributes: Record<string, string | number>): SVGElementTagNameMap[K] {
  const made = document.createElementNS(SVG, name);
  for (const [attribute, value] of Object.entries(attributes)) made.setAttribute(attribute, String(value));
  return made;
}

/**
 * Draws the diagram into `host`. `onChoose` is called with the number of
 * the box that was opened, or with null when the open box was closed.
 */
export function buildDiagram(host: HTMLElement, labels: string[], panelId: string, onChoose: (index: number | null) => void): void {
  const narrow = window.matchMedia(NARROW);
  let chosen: number | null = null;

  const draw = () => {
    const layout = layoutFor(narrow.matches, labels.length);
    const svg = node("svg", { viewBox: `0 0 ${layout.width} ${layout.height}`, role: "group", "aria-label": "The four steps from the equation to the bills" });
    svg.classList.add("how-diagram");
    if (layout.vertical) svg.classList.add("vertical");

    labels.forEach((label, i) => {
      const { x, y } = layout.corner(i);
      const { width, height } = layout.box;
      if (i > 0) {
        // An arrow from the box before to this one.
        const before = layout.corner(i - 1);
        const path = layout.vertical
          ? `M ${x + width / 2} ${before.y + height + 5} V ${y - 7} m -6 -7 l 6 8 l 6 -8`
          : `M ${before.x + width + 5} ${y + height / 2} H ${x - 7} m -7 -6 l 8 6 l -8 6`;
        svg.append(node("path", { d: path, class: "how-arrow", "aria-hidden": "true" }));
      }
      const box = node("g", { class: "how-box", role: "button", tabindex: 0, "aria-expanded": String(chosen === i), "aria-controls": panelId, "aria-label": label });
      box.append(node("rect", { x, y, width, height, rx: 10 }));
      const text = node("text", { x: x + width / 2, y: y + height / 2, "text-anchor": "middle", "dominant-baseline": "central", "aria-hidden": "true" });
      text.textContent = label;
      box.append(text);
      const choose = () => {
        chosen = chosen === i ? null : i;
        for (const [j, other] of Array.from(svg.querySelectorAll(".how-box")).entries()) other.setAttribute("aria-expanded", String(chosen === j));
        onChoose(chosen);
      };
      box.addEventListener("click", choose);
      box.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        choose();
      });
      svg.append(box);
    });
    host.replaceChildren(svg);
  };

  narrow.addEventListener("change", draw);
  draw();
}
