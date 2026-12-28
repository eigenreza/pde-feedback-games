// The formula renderer. It is bundled with the site, fonts included, and
// is fetched from the site itself the first time a formula is shown.

import katex from "katex";
import "katex/dist/katex.min.css";

/** Draws a formula written in TeX into an element, in place of its plain text. */
export function renderFormula(target: HTMLElement, tex: string, display: boolean): void {
  katex.render(tex, target, { displayMode: display, throwOnError: false });
}
