// The guided tour of the Play page: six small cards, each next to the thing
// it talks about. A card takes its own room in the page, so it covers no
// control, and the page stays usable while it is open. Escape closes it.

interface Step {
  text: string;
  /** The element the card points at. */
  target: string;
  /**
   * Where the card goes in the page: right after this element, so that Tab
   * reaches it next. An element of the class "tour-slot" takes the card
   * inside itself.
   */
  host: string;
}

const STEPS: Step[] = [
  { text: "This rod heats itself where it is warm. Left alone, it runs away.", target: "#rod", host: "#stage" },
  { text: "Blue pushes here, Orange pushes there. Each has its own bill.", target: "#zones-anchor", host: "#stage" },
  { text: "These are the rules of the game. Try Rivals.", target: "#rules", host: "#rules" },
  { text: "Now let Blue commit to a rule, and watch the bills.", target: "#cards", host: "#cards" },
  { text: "Bump the rod. Then try the same under a plan.", target: "#rod", host: "#stage" },
  { text: "Want the full comparison, or to see how the rule is found? Visit Compare and How it is computed.", target: "#nav-compare", host: "#tour-top" },
];

export class Tour {
  private readonly card: HTMLElement;
  private readonly count: HTMLElement;
  private readonly text: HTMLElement;
  private readonly back: HTMLButtonElement;
  private readonly next: HTMLButtonElement;
  private readonly skip: HTMLButtonElement;
  private index = -1;
  private target: HTMLElement | null = null;
  private readonly onKey = (event: KeyboardEvent) => {
    if (event.key === "Escape") this.close();
  };

  constructor() {
    this.card = document.createElement("section");
    this.card.id = "tour-card";
    this.card.className = "tour-card";
    this.card.setAttribute("role", "dialog");
    this.card.setAttribute("aria-modal", "false");
    this.card.setAttribute("aria-labelledby", "tour-count");
    this.card.setAttribute("aria-describedby", "tour-text");
    this.card.tabIndex = -1;
    this.count = document.createElement("p");
    this.count.id = "tour-count";
    this.count.className = "tour-count";
    this.text = document.createElement("p");
    this.text.id = "tour-text";
    this.text.className = "tour-text";
    this.text.setAttribute("aria-live", "polite");
    this.back = this.button("tour-back", "Back", () => this.show(this.index - 1));
    this.next = this.button("tour-next", "Next", () => (this.index === STEPS.length - 1 ? this.close() : this.show(this.index + 1)));
    this.next.classList.add("primary");
    this.skip = this.button("tour-skip", "Skip", () => this.close());
    const buttons = document.createElement("div");
    buttons.className = "tour-buttons";
    buttons.append(this.back, this.next, this.skip);
    this.card.append(this.count, this.text, buttons);
  }

  get open(): boolean {
    return this.index >= 0;
  }

  /** Opens the tour at its first card. */
  start(): void {
    if (!this.open) document.addEventListener("keydown", this.onKey);
    this.show(0);
  }

  close(): void {
    if (!this.open) return;
    this.index = -1;
    this.target?.classList.remove("tour-target");
    this.target = null;
    this.card.remove();
    document.removeEventListener("keydown", this.onKey);
    document.getElementById("tour-start")?.focus();
  }

  private button(id: string, label: string, onClick: () => void): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.id = id;
    button.textContent = label;
    button.addEventListener("click", onClick);
    return button;
  }

  private show(index: number): void {
    const step = STEPS[index];
    // A visitor who steps with the keyboard stays on the button that was pressed.
    const used = [this.back, this.next].find((button) => button === document.activeElement);
    this.index = index;
    this.target?.classList.remove("tour-target");
    this.target = document.querySelector<HTMLElement>(step.target);
    this.target?.classList.add("tour-target");
    this.count.textContent = `Tour, step ${index + 1} of ${STEPS.length}`;
    this.text.textContent = step.text;
    this.back.disabled = index === 0;
    const last = index === STEPS.length - 1;
    this.next.textContent = last ? "Done" : "Next";
    this.skip.hidden = last;
    const host = document.querySelector<HTMLElement>(step.host);
    if (host?.classList.contains("tour-slot")) host.append(this.card);
    else host?.after(this.card);
    if (used && !used.disabled) used.focus({ preventScroll: true });
    else if (used) this.next.focus({ preventScroll: true });
    else this.card.focus({ preventScroll: true });
    // The target first and the card second, so that on a small screen the card is in view for certain.
    this.target?.scrollIntoView({ block: "nearest" });
    this.card.scrollIntoView({ block: "nearest" });
  }
}
