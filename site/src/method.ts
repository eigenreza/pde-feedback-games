// Entry of the page How it is computed: the replay of the loop, the rules
// as curves for more and more wave shapes, the picture of one surface, and
// the three checks.

import { formatTick } from "./chart-math";
import { Chart, mountChart } from "./charts";
import { definitions, formula, paragraph, renderWhenOpened } from "./details";
import { setUpLayout } from "./layout";
import { docLink, paperList } from "./links";
import {
  billChart,
  CHECKS,
  checkSentence,
  lastStep,
  LOOP,
  MethodData,
  refinementChart,
  refinementSentence,
  ruleChart,
  sliceSentence,
  sliceTop,
  stepSentence,
  surfaceAt,
} from "./method-facts";
import { element, loadData, numbersTable, reducedMotion } from "./page";

const SVG = "http://www.w3.org/2000/svg";
/** Time for one box of the loop to stay lit while the replay runs, in milliseconds. */
const BOX_TIME = 300;

function svg<K extends keyof SVGElementTagNameMap>(name: K, attributes: Record<string, string | number>, className?: string): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (className) node.setAttribute("class", className);
  return node;
}

// ---------------------------------------------------------------- the loop, replayed
class Replay {
  private step = 0;
  private playing = false;
  /** The box of the loop that is lit while the replay runs, and the time at which it was lit. */
  private box = 0;
  private boxBegan = 0;
  private readonly boxes: HTMLLIElement[];
  private readonly bill: Chart;
  private readonly rule: Chart;
  private readonly slider = element<HTMLInputElement>("loop-step");
  private readonly button = element<HTMLButtonElement>("loop-play");

  constructor(private readonly data: MethodData) {
    this.boxes = LOOP.map((label) => {
      const box = document.createElement("li");
      box.textContent = label;
      return box;
    });
    element("loop").replaceChildren(...this.boxes);
    this.bill = mountChart(element("bill-chart"), billChart(data, 0), { name: "Blue's average bill at each step of the loop" });
    this.rule = mountChart(element("rule-chart"), ruleChart(data, 0), { name: "Blue's rule at the current step, as a curve along the rod" });
    this.slider.max = String(lastStep(data));
    this.slider.addEventListener("input", () => {
      this.pause();
      this.show(Number(this.slider.value));
    });
    this.button.addEventListener("click", () => (this.playing ? this.pause() : this.play()));
    this.show(0);
  }

  private light(index: number | null): void {
    this.boxes.forEach((box, position) => {
      box.classList.toggle("lit", position === index);
      if (position === index) box.setAttribute("aria-current", "step");
      else box.removeAttribute("aria-current");
    });
  }

  /** Shows a step at rest: its bills, its rule, and no box lit. */
  private show(step: number): void {
    this.step = step;
    this.slider.value = String(step);
    const count = `Step ${step} of ${lastStep(this.data)}`;
    this.slider.setAttribute("aria-valuetext", count);
    element("loop-count").textContent = count;
    this.bill.update(billChart(this.data, step));
    this.rule.update(ruleChart(this.data, step));
    element("loop-sentence").textContent = stepSentence(this.data, step);
    if (!this.playing) this.light(null);
  }

  private play(): void {
    // Play at the end starts over from what Blue does as a rival.
    if (this.step === lastStep(this.data)) this.show(0);
    this.playing = true;
    this.button.textContent = "Pause";
    this.box = 0;
    this.boxBegan = performance.now();
    this.light(0);
    requestAnimationFrame((time) => this.frame(time));
  }

  private pause(): void {
    if (!this.playing) return;
    this.playing = false;
    this.button.textContent = "Play";
    this.show(this.step);
  }

  /**
   * One frame of the replay. The four boxes light up in turn, each for at
   * least one frame, however late a frame comes. While the last one is lit,
   * the curve moves to the rule of the next step.
   */
  private frame(time: number): void {
    if (!this.playing) return;
    const improving = this.box === LOOP.length - 1;
    const share = Math.min(1, (time - this.boxBegan) / BOX_TIME);
    if (improving && !reducedMotion()) this.rule.frame(ruleChart(this.data, this.step + share));
    if (share >= 1) {
      if (this.step === lastStep(this.data) && this.box === LOOP.length - 2) {
        // At the last step the rule can no longer be improved, so the loop stops after the bills.
        this.pause();
        return;
      }
      if (improving) {
        this.show(this.step + 1);
        this.box = 0;
      } else {
        this.box += 1;
      }
      this.boxBegan = time;
      this.light(this.box);
    }
    requestAnimationFrame((next) => this.frame(next));
  }
}

// ---------------------------------------------------------------- more wave shapes
function setUpRefinement(data: MethodData): void {
  const slider = element<HTMLInputElement>("modes");
  const start = Math.max(0, data.refinement.findIndex((row) => row.modes === data.descent.modes));
  const chart = mountChart(element("modes-chart"), refinementChart(data, start), { name: "Both rules as curves along the rod" });
  const show = (index: number) => {
    const count = `${data.refinement[index].modes} wave shapes`;
    slider.setAttribute("aria-valuetext", count);
    element("modes-count").textContent = count;
    chart.update(refinementChart(data, index));
    element("modes-sentence").textContent = refinementSentence(data, index);
  };
  slider.max = String(data.refinement.length - 1);
  slider.value = String(start);
  slider.addEventListener("input", () => show(Number(slider.value)));
  show(start);
}

// ---------------------------------------------------------------- the surface
/** The shade of a bill between zero and the top of the scale, as a mix of the two ends of the scale. */
function shade(value: number, top: number): string {
  const part = Math.round(Math.max(0, Math.min(1, value / top)) * 100);
  return `color-mix(in srgb, var(--shade-high) ${part}%, var(--shade-low))`;
}

function drawSurface(data: MethodData): void {
  const slice = data.slice;
  const top = sliceTop(data);
  const size = 320;
  const margin = { left: 46, right: 10, top: 10, bottom: 86 };
  const plot = size - margin.left - margin.right;
  const reach = slice.radius * 1.08;
  const x = (a: number) => margin.left + ((a + reach) / (2 * reach)) * plot;
  const y = (b: number) => margin.top + ((reach - b) / (2 * reach)) * plot;
  const height = margin.top + plot + margin.bottom;
  const root = svg("svg", { viewBox: `0 0 ${size} ${height}`, role: "img", "aria-label": "Blue's surface over two wave shapes, with the measured bills as dots", "aria-describedby": "surface-sentence" }, "chart surface-picture");

  // The surface, as small squares inside the disk that holds the dots.
  const cells = 36;
  const side = (2 * reach) / cells;
  for (let row = 0; row < cells; row++) {
    for (let column = 0; column < cells; column++) {
      const a = -reach + (column + 0.5) * side;
      const b = reach - (row + 0.5) * side;
      if (Math.hypot(a, b) > reach) continue;
      const cell = svg("rect", { x: x(a - side / 2), y: y(b + side / 2), width: plot / cells + 0.6, height: plot / cells + 0.6 });
      cell.style.fill = shade(surfaceAt(slice.terms, a, b), top);
      root.append(cell);
    }
  }
  for (const point of slice.points) {
    const dot = svg("circle", { cx: x(point.a), cy: y(point.b), r: 6.5 }, "surface-dot");
    dot.style.fill = shade(point.measured, top);
    root.append(svg("circle", { cx: x(point.a), cy: y(point.b), r: 8 }, "surface-rim"), dot);
  }

  // Axes through the rest state, with the reach of the dots marked.
  const text = (content: string, at: [number, number], anchor: string) => {
    const node = svg("text", { x: at[0], y: at[1], "text-anchor": anchor }, "chart-text axis");
    node.textContent = content;
    return node;
  };
  const base = margin.top + plot;
  for (const tick of [-slice.radius, 0, slice.radius]) {
    root.append(svg("line", { x1: x(tick), x2: x(tick), y1: base, y2: base + 5 }, "tick"), text(formatTick(tick), [x(tick), base + 19], "middle"));
    root.append(svg("line", { x1: margin.left - 5, x2: margin.left, y1: y(tick), y2: y(tick) }, "tick"), text(formatTick(tick), [margin.left - 8, y(tick) + 5], "end"));
  }
  root.append(text("amount of the flat shape", [margin.left + plot / 2, base + 38], "middle"));
  const upright = text("amount of the first wave", [0, 0], "middle");
  upright.setAttribute("transform", `translate(12 ${margin.top + plot / 2}) rotate(-90)`);
  root.append(upright);

  // The scale: the shades from a bill of zero to the highest bill of the picture.
  const steps = 24;
  const scaleTop = base + 52;
  for (let index = 0; index < steps; index++) {
    const cell = svg("rect", { x: margin.left + (index * plot) / steps, y: scaleTop, width: plot / steps + 0.6, height: 12 });
    cell.style.fill = shade(((index + 0.5) / steps) * top, top);
    root.append(cell);
  }
  root.append(svg("rect", { x: margin.left, y: scaleTop, width: plot, height: 12 }, "scale-frame"));
  root.append(text("bill 0", [margin.left, scaleTop + 28], "start"), text(`bill ${formatTick(Number(top.toPrecision(3)))}`, [margin.left + plot, scaleTop + 28], "end"));

  element("surface").replaceChildren(root);
  element("surface-sentence").textContent = sliceSentence(data);
  const cell = (value: number) => value.toPrecision(4);
  element("surface-table").replaceChildren(
    numbersTable(
      "Blue's surface and the measured bills",
      ["Flat shape", "First wave", "Measured bill", "Surface", "Part of degree two"],
      slice.points.map((point) => [point.a.toFixed(3), point.b.toFixed(3), cell(point.measured), cell(point.surface), cell(point.quadratic)]),
    ),
  );
}

// ---------------------------------------------------------------- known answers
const CHECK_MARK =
  '<svg viewBox="0 0 24 24" width="26" height="26" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="10.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M7 12.5l3.4 3.4L17 9" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';

function buildTiles(data: MethodData): void {
  const tiles = CHECKS.map((check) => {
    const tile = document.createElement("li");
    tile.className = "tile";
    tile.id = `tile-${check.key}`;
    const title = document.createElement("h3");
    const passed = data.checks[check.key].passed;
    if (passed) {
      const mark = document.createElement("span");
      mark.className = "check-mark";
      mark.innerHTML = CHECK_MARK;
      const word = document.createElement("span");
      word.className = "visually-hidden";
      word.textContent = "Passed: ";
      title.append(mark, word);
    }
    title.append(check.label);
    const text = document.createElement("p");
    text.textContent = checkSentence(data, check.key);
    tile.append(title, text);
    return tile;
  });
  element("tiles").replaceChildren(...tiles);
}

// ---------------------------------------------------------------- details
function describe(data: MethodData, body: HTMLElement): void {
  const descent = data.descent;
  const slice = data.slice;
  const checks = data.checks;
  const list = (...links: HTMLAnchorElement[]) => {
    const holder = document.createElement("ul");
    for (const link of links) {
      const item = document.createElement("li");
      item.append(link);
      holder.append(item);
    }
    return holder;
  };
  body.replaceChildren(
    paragraph(
      `The loop works on the simple rod with ${descent.modes} wave shapes. The state x holds their coefficients, and A, B₁, B₂ are the matrices of the rod and of the two stretches. Blue's rule is u₁ = -K x, with K restricted to the first ${descent.leader_modes} wave shapes.`,
    ),
    definitions([
      [
        "Orange's best reply",
        [
          "Orange's rule is u₂ = -K₂ x with K₂ = B₂ᵀ P₂ / r₂, where P₂ is the stabilizing solution of a Riccati equation for the rod under Blue's rule.",
          formula(
            "(A - B_1 K)^{\\mathsf T} P_2 + P_2 (A - B_1 K) - P_2 B_2 B_2^{\\mathsf T} P_2 / r_2 + Q_2 + s_2 K^{\\mathsf T} K = 0",
            "(A - B₁K)ᵀ P₂ + P₂ (A - B₁K) - P₂ B₂ B₂ᵀ P₂ / r₂ + Q₂ + s₂ KᵀK = 0",
            true,
          ),
          "A rule of Blue is admissible when this solution exists.",
        ],
      ],
      [
        "Both bills",
        [
          "With the closed loop A_c = A - B₁K - B₂K₂, Blue's bill from the start x₀ is x₀ᵀ P₁ x₀, and Orange's is x₀ᵀ P₂ x₀.",
          formula(
            "A_c^{\\mathsf T} P_1 + P_1 A_c + Q_1 + r_1 K^{\\mathsf T} K + s_1 K_2^{\\mathsf T} K_2 = 0",
            "A_cᵀ P₁ + P₁ A_c + Q₁ + r₁ KᵀK + s₁ K₂ᵀK₂ = 0",
            true,
          ),
          "Blue's average bill over random starts with covariance Σ is J(K) = trace(P₁ Σ). The random starts are those of the Play page.",
        ],
      ],
      [
        "The gradient",
        [
          "Two more linear equations give the direction in which the bill falls fastest.",
          formula(
            "A_c X + X A_c^{\\mathsf T} + \\Sigma = 0, \\qquad A_c Y + Y A_c^{\\mathsf T} + \\tfrac12 (W + W^{\\mathsf T}) = 0, \\qquad W = 2 (s_1 X K_2^{\\mathsf T} - X P_1 B_2) B_2^{\\mathsf T} / r_2",
            "A_c X + X A_cᵀ + Σ = 0,   A_c Y + Y A_cᵀ + (W + Wᵀ)/2 = 0,   W = 2 (s₁ X K₂ᵀ - X P₁ B₂) B₂ᵀ / r₂",
            true,
          ),
          formula(
            "\\nabla J(K) = 2 \\left[ (r_1 K - B_1^{\\mathsf T} P_1) X + (s_2 K - B_1^{\\mathsf T} P_2) Y \\right]",
            "grad J(K) = 2 [ (r₁K - B₁ᵀP₁) X + (s₂K - B₁ᵀP₂) Y ]",
            true,
          ),
        ],
      ],
      [
        "Improving the rule",
        [
          `A quasi-Newton method with a line search that accepts admissible rules only. The run shown took ${lastStep(data)} steps and solved ${descent.riccati_solves} Riccati equations. It starts from Blue's rival rule cut to its first ${descent.leader_modes} wave shapes, and it stops when the gradient has vanished to rounding.`,
        ],
      ],
      [
        "The surface",
        [
          `For the rod that fights back, the surfaces are Taylor polynomials of degree ${slice.degree} around the rest state. Their coefficients are computed degree by degree from the equations that the bills satisfy. They are not fitted to data. ` +
            `The dots are a separate check. Each is Blue's bill added up along a simulated run of the rod with ${slice.modes} wave shapes under the stored rules, until time ${slice.bill_time}. ` +
            `The dots reach out to ${slice.radius} from rest, and the rules are trusted out to ${slice.trusted_radius}. The surface and the rules that come from it are approximate, and more so far from rest.`,
        ],
      ],
      [
        "The three checks",
        [
          `Each check runs the loop with ${checks.modes} wave shapes and no restriction on Blue's rule, from ${checks.one_controller.start_factor} times the known rule. A check passes when the rule agrees to ${checks.gain_digits_required} digits and the bill to ${checks.bill_digits_required} digits. ` +
            `For pure opponents, Orange's effort is priced at ${formatTick(Number((checks.opponents.penalty ?? 0).toPrecision(4)))}, four times the smallest price for which that game has a value, and the gradient at the known rule vanishes to ${checks.opponents.slope_digits} digits.`,
        ],
      ],
    ]),
    numbersTable(
      "the three checks",
      ["Check", "Known bill", "Bill found", "Digits of the rule", "Digits of the bill", "Steps"],
      CHECKS.map((check) => {
        const entry = checks[check.key];
        return [check.label, entry.known_bill.toPrecision(12), entry.found_bill.toPrecision(12), String(entry.rule_digits), String(entry.bill_digits), String(entry.iterations)];
      }),
    ),
    paragraph("More on the method and on its tests."),
    list(docLink("linear-quadratic"), docLink("value-functions"), docLink("evaluation"), docLink("site")),
    paragraph("The two papers behind the site."),
    paperList(),
  );
}

function show(data: MethodData): void {
  // The page is shown first, so that each chart is drawn at the width it has on the page.
  element("content").hidden = false;
  new Replay(data);
  setUpRefinement(data);
  drawSurface(data);
  buildTiles(data);
  describe(data, element("details-body"));
  renderWhenOpened(element<HTMLDetailsElement>("details"));
}

setUpLayout("method");
loadData<MethodData>("method.json", show);
