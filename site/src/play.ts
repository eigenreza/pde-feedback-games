// The Play page: one rod, two controllers, five sets of rules.

import { renderFormulas, renderWhenOpened } from "./details";
import { isLight } from "./layout";
import { ModelSource, PlayModel } from "./models";
import { DISPLAY_RANGE, RodView, drawTrace } from "./rod";
import { bumpCoefficients, projectSamples } from "./shapes";
import { norm, Rule, shareWithin, Simulation } from "./sim";

/**
 * The name of each set of rules with its plain line and its caption. The line
 * for "No one steers" and the caption of the plan depend on the rod, which
 * supplies them.
 */
const RULE_TEXT: Record<Rule, { label: string; gloss: string; caption: string }> = {
  none: { label: "No one steers", gloss: "", caption: "" },
  team: { label: "Team", gloss: "Blue and Orange share one bill.", caption: "" },
  rivals: { label: "Rivals", gloss: "Each looks after its own bill and nobody promises anything.", caption: "" },
  plan: { label: "Blue announces a plan", gloss: "Blue fixes its whole schedule in advance and Orange replies.", caption: "" },
  committed: {
    label: "Blue commits to a rule",
    gloss: "Blue announces how it will react to whatever the rod does, and Orange adapts.",
    caption: "Blue's rule is made for the average over many starting shapes. On a single shape it can cost Blue more than playing as a rival.",
  },
};

const RULE_ORDER: Rule[] = ["none", "team", "rivals", "plan", "committed"];

/** Name of the starting shape that the visitor draws. */
const OWN = "own";

const SHAPES: { key: string; label: string }[] = [
  { key: "one-hump", label: "One hump" },
  { key: "two-humps", label: "Two humps" },
  { key: "tilt", label: "Tilt" },
  { key: "ripple", label: "Ripple" },
  { key: OWN, label: "Draw your own" },
];

const BUMP_REDUCED = "That bump is larger than the rules were made for, so it was reduced.";
const SHAPE_REDUCED = "That shape is taller than the rules were made for, so it was reduced.";
const LEFT_RANGE = "The rod left the range where these rules are valid. Restart, or choose a gentler start.";
const RAN_AWAY = "The rod ran away. With no one steering, warm parts keep getting warmer. Choose other rules, or press Play to watch again.";
const DRAW_FIRST = "Drag along the rod to draw a shape first.";
const DRAW_HELP = "Drag along the rod to draw a shape, or build one with Bump here. Then press Play.";
const ROD_LOADING = "Loading this rod.";

/** Model time that passes per second on screen. */
const SPEED = 0.6;
/** A run is stopped when the rod is this hot somewhere, twice what the picture shows. */
const RUNAWAY = 2 * DISPLAY_RANGE;
/** A drawn shape is kept this far inside the picture. */
const DRAW_LIMIT = 0.8 * DISPLAY_RANGE;
const DRAW_SAMPLES = 256;
/** Width of a bump as a share of the rod, and the largest bump. */
const BUMP_WIDTH = 0.06;
const BUMP_LIMIT = 0.6;
/** Below this temperature everywhere the rod counts as settled. */
const SETTLED = 1e-3;
/** Between two descriptions, a hottest temperature that changes by less than this share counts as holding still. */
const STILL = 1e-4;
/** Below this temperature and push the run is not integrated further until the next bump. */
const AT_REST = 1e-9;
/** Mode coefficients this small in a preset shape are rounding noise and are set to zero. */
const NOISE = 1e-12;
/** Every this many time steps the strip of the last moments and the bill traces get a point. */
const RECORD_EVERY = 6;

type Status = "running" | "paused" | "drawing" | "stopped";

function element<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

function clamp(value: number, limit: number): number {
  return Math.max(-limit, Math.min(limit, value));
}

export class PlayPage {
  private readonly sources: ModelSource[];
  private readonly loaded = new Map<ModelSource, PlayModel>();
  private source: ModelSource;
  /** Counts the choices of a rod, so that a rod that arrives after a later choice is not shown. */
  private rodChoices = 0;
  private model: PlayModel;
  private readonly view: RodView;
  private readonly record = element("run-state").dataset;
  private readonly still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  private simulation: Simulation;
  private rule: Rule = "committed";
  private shape: string;
  private start: Float64Array;
  private status: Status = "running";
  private bumped = false;
  private resting = false;
  private peak = 0;
  private describedPeak = 0;
  private debt = 0;
  private lastFrame = 0;
  private lastDescription = 0;
  private lastBump = 0;
  private recordCounter = 0;
  private readonly traces: [number[], number[]] = [[], []];
  private readonly drawn = new Float64Array(DRAW_SAMPLES);
  private lastDrawIndex = -1;
  private hintDone = false;
  private aiming = false;

  /** `first` is the loaded rod of the first source. The other rods are loaded when they are chosen. */
  constructor(sources: ModelSource[], first: PlayModel) {
    this.sources = sources;
    this.source = sources[0];
    this.loaded.set(this.source, first);
    this.model = first;
    this.shape = this.model.defaultProfile;
    this.start = this.preset(this.shape);
    this.view = new RodView(element<HTMLCanvasElement>("rod"), this.model.rod.modes, this.model.zones);
    this.simulation = new Simulation(this.model.rod, this.rule, this.start, this.shape);
    this.buildOptions();
    this.model.describe(element("details-body"));
    renderWhenOpened(element<HTMLDetailsElement>("details"));
    this.bindControls();
    // With reduced motion the page opens on a still frame, and Play starts the run.
    this.restart(this.still);
    new ResizeObserver(() => {
      this.view.measure();
      this.render();
    }).observe(this.view.canvas);
    requestAnimationFrame((time) => this.frame(time));
  }

  /** Draws everything again, for example after the theme changed. */
  refresh(): void {
    this.render();
  }

  // ---------------------------------------------------------------- controls
  private buildOptions(): void {
    const rods = element("rod-options");
    for (const source of this.sources) {
      rods.append(this.option("rod", source.key, source.label, source === this.source, () => void this.chooseSource(source)));
    }
    element("rod-gloss").textContent = this.source.gloss;
    const rules = element("rule-options");
    for (const rule of RULE_ORDER) {
      rules.append(this.option("rule", rule, RULE_TEXT[rule].label, rule === this.rule, () => this.chooseRule(rule)));
    }
    const shapes = element("shape-options");
    for (const shape of SHAPES) {
      const option = this.option("shape", shape.key, shape.label, shape.key === this.shape, () => this.chooseShape(shape.key));
      if (shape.key === OWN) {
        // Choosing "Draw your own" a second time clears the drawing and starts over.
        option.querySelector("input")!.addEventListener("click", () => {
          if (this.shape === OWN && this.status !== "drawing") this.chooseShape(OWN);
        });
      }
      shapes.append(option);
    }
    this.showRuleText();
    this.updateAvailability();
  }

  private option(group: string, value: string, text: string, checked: boolean, onChoose: () => void): HTMLLabelElement {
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

  private bindControls(): void {
    element("play").addEventListener("click", () => this.togglePlay());
    element("restart").addEventListener("click", () => this.restartFromControls());
    const place = element<HTMLInputElement>("bump-place");
    const size = element<HTMLInputElement>("bump-size");
    const describeSliders = () => {
      place.setAttribute("aria-valuetext", `${Math.round(Number(place.value) * 100)} percent of the way from Blue's end to Orange's end`);
      const strength = Number(size.value);
      const share = Math.round((Math.abs(strength) / BUMP_LIMIT) * 100);
      size.setAttribute("aria-valuetext", strength === 0 ? "no bump" : `${share} percent of the largest bump, ${strength > 0 ? "warmer" : "colder"}`);
      this.render();
    };
    place.addEventListener("input", describeSliders);
    size.addEventListener("input", describeSliders);
    describeSliders();
    element("bump").addEventListener("click", () => this.bump(Number(place.value), Number(size.value)));
    // While the bump controls are in use, the rod shows where the bump would land.
    const controls = element("bump-controls");
    controls.addEventListener("focusin", () => {
      this.aiming = true;
      this.render();
    });
    controls.addEventListener("focusout", () => {
      this.aiming = false;
      this.render();
    });

    const canvas = this.view.canvas;
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      this.lastDrawIndex = -1;
      this.pointer(event);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (event.buttons !== 0 || event.pointerType === "touch") this.pointer(event);
    });
    canvas.addEventListener("pointerup", () => (this.lastDrawIndex = -1));
  }

  /**
   * Switches to another rod. Its data are fetched the first time. Until they
   * have arrived the current run goes on, and if they cannot be fetched the
   * page stays on the current rod and offers to try again.
   */
  private async chooseSource(source: ModelSource): Promise<void> {
    const choice = ++this.rodChoices;
    const error = element("rod-error");
    const gloss = element("rod-gloss");
    error.hidden = true;
    let model = this.loaded.get(source);
    if (!model) {
      gloss.textContent = ROD_LOADING;
      try {
        model = await source.load();
      } catch {
        if (choice !== this.rodChoices) return;
        element<HTMLInputElement>(`rod-${this.source.key}`).checked = true;
        gloss.textContent = this.source.gloss;
        error.hidden = false;
        element("rod-retry").onclick = () => {
          element<HTMLInputElement>(`rod-${source.key}`).checked = true;
          void this.chooseSource(source);
        };
        return;
      }
      this.loaded.set(source, model);
      if (choice !== this.rodChoices) return;
    }
    gloss.textContent = source.gloss;
    if (source === this.source) return;
    this.source = source;
    this.chooseModel(model);
  }

  private chooseModel(model: PlayModel): void {
    this.model = model;
    this.view.configure(model.rod.modes, model.zones);
    if (this.shape !== OWN && !(this.shape in model.profiles)) {
      this.shape = model.defaultProfile;
      element<HTMLInputElement>(`shape-${this.shape}`).checked = true;
    }
    this.start = this.shape === OWN ? projectSamples(model.rod.modes, this.drawn) : this.preset(this.shape);
    this.model.describe(element("details-body"));
    void renderFormulas(element<HTMLDetailsElement>("details"));
    if (!model.rod.hasLaw(this.rule, model.defaultProfile)) {
      // This rod does not have the rules that were in use, so the page goes back to the default ones.
      this.rule = "committed";
      element<HTMLInputElement>("rule-committed").checked = true;
    }
    // A law for a drawn shape may be missing on this rod; choosing the rules again settles that.
    this.chooseRule(this.rule);
  }

  private chooseRule(rule: Rule): void {
    this.rule = rule;
    this.showRuleText();
    this.updateAvailability();
    if (this.shape === OWN && !this.model.rod.hasLaw(rule, null)) {
      // These rules have no law for a drawn shape, so the run goes back to a preset shape.
      this.shape = this.model.defaultProfile;
      this.start = this.preset(this.shape);
      element<HTMLInputElement>(`shape-${this.shape}`).checked = true;
      this.shapeGloss(this.model.missingLaw(rule));
      this.restart(this.keepStill());
      return;
    }
    // A drawn shape may be larger than these rules are trusted for.
    const reduced = this.shape === OWN && this.fitDrawing();
    if (this.status === "drawing") {
      this.simulation = new Simulation(this.model.rod, this.rule, this.start, null);
      this.notice(reduced ? SHAPE_REDUCED : "");
      this.measurePeak();
      this.updateSentence();
      this.render();
      this.describe();
      return;
    }
    this.restart(this.keepStill());
    if (reduced) this.notice(SHAPE_REDUCED);
  }

  /** With reduced motion, a run that is paused stays paused when the rules or the shape change. */
  private keepStill(): boolean {
    return this.still && this.status === "paused";
  }

  private chooseShape(shape: string): void {
    this.shape = shape;
    if (shape === OWN) {
      this.drawn.fill(0);
      this.start = new Float64Array(this.model.rod.modes);
      this.restart(true);
      this.status = "drawing";
      this.shapeGloss(DRAW_HELP);
      this.updateStatus();
      this.render();
      this.describe();
      return;
    }
    this.start = this.preset(shape);
    this.restart(this.keepStill());
    // The line under the shapes goes away, unless it says why a drawn shape is not offered.
    this.updateAvailability();
  }

  /**
   * Disables what the rod does not offer: rules without a law for the preset shapes,
   * and "Draw your own" under rules that have no law for a drawn shape, with the reason.
   */
  private updateAvailability(): void {
    for (const rule of RULE_ORDER) {
      element<HTMLInputElement>(`rule-${rule}`).disabled = !this.model.rod.hasLaw(rule, this.model.defaultProfile);
    }
    const own = element<HTMLInputElement>(`shape-${OWN}`);
    const available = this.model.rod.hasLaw(this.rule, null);
    own.disabled = !available;
    if (!available) this.shapeGloss(this.model.missingLaw(this.rule));
    else if (this.status !== "drawing") this.shapeGloss("");
  }

  private showRuleText(): void {
    element("rule-gloss").textContent = this.rule === "none" ? this.model.unsteered.gloss : RULE_TEXT[this.rule].gloss;
    const caption = element("rule-caption");
    caption.textContent = this.rule === "plan" ? this.model.planCaption : RULE_TEXT[this.rule].caption;
    caption.hidden = caption.textContent === "";
  }

  private shapeGloss(text: string): void {
    const gloss = element("shape-gloss");
    gloss.textContent = text;
    gloss.hidden = text === "";
  }

  /** Mode coefficients of a preset shape, without rounding noise. */
  private preset(shape: string): Float64Array {
    const coefficients = Float64Array.from(this.model.profiles[shape]);
    for (let i = 0; i < coefficients.length; i++) if (Math.abs(coefficients[i]) < NOISE) coefficients[i] = 0;
    return coefficients;
  }

  private togglePlay(): void {
    if (this.status === "running") this.status = "paused";
    else if (this.status === "paused") this.status = "running";
    else if (this.status === "drawing" && this.start.every((value) => value === 0)) {
      this.notice(DRAW_FIRST);
      return;
    } else {
      // After drawing a shape and after a run was stopped, Play starts the next run.
      this.restart(false);
      return;
    }
    this.updateStatus();
    this.render();
  }

  private restartFromControls(): void {
    if (this.status === "drawing" && this.start.every((value) => value === 0)) {
      this.notice(DRAW_FIRST);
      return;
    }
    this.restart(false);
  }

  /** Starts a run from the current starting shape under the current rules. */
  private restart(paused: boolean): void {
    this.simulation = new Simulation(this.model.rod, this.rule, this.start, this.shape === OWN ? null : this.shape);
    this.status = paused ? "paused" : "running";
    this.bumped = false;
    this.resting = false;
    this.debt = 0;
    this.recordCounter = 0;
    this.traces[0].length = 0;
    this.traces[1].length = 0;
    this.view.clearHistory();
    this.notice("");
    if (this.shape === OWN) this.shapeGloss("");
    this.measurePeak();
    this.updateStatus();
    this.updateSentence();
    this.render();
    this.describe();
  }

  private updateStatus(): void {
    element("play").textContent = this.status === "running" ? "Pause" : "Play";
    this.record.status = this.status;
  }

  // ---------------------------------------------------------------- pointer and bumps
  private pointer(event: PointerEvent): void {
    const { x, value } = this.view.locate(event);
    if (this.status === "drawing") {
      this.drawAt(x, value);
      return;
    }
    if (this.status === "stopped") return;
    const now = performance.now();
    if (now - this.lastBump < 160) return;
    this.lastBump = now;
    const profile = this.view.profile(this.simulation.state);
    const here = profile[Math.min(profile.length - 1, Math.floor(x * profile.length))];
    const pull = clamp(0.6 * (value - here), BUMP_LIMIT);
    if (Math.abs(pull) > 0.02) this.bump(x, pull);
  }

  private drawAt(x: number, value: number): void {
    const index = Math.min(DRAW_SAMPLES - 1, Math.floor(x * DRAW_SAMPLES));
    const height = clamp(value, DRAW_LIMIT);
    const from = this.lastDrawIndex < 0 ? index : this.lastDrawIndex;
    const first = this.drawn[from];
    const low = Math.min(from, index);
    const high = Math.max(from, index);
    for (let j = low; j <= high; j++) {
      const weight = high === low ? 1 : Math.abs(j - from) / (high - low);
      this.drawn[j] = this.lastDrawIndex < 0 ? height : first + (height - first) * weight;
    }
    this.lastDrawIndex = index;
    this.useDrawing(height !== value);
  }

  /**
   * Scales the drawing down to the largest start that the current rules are
   * trusted for. Returns whether that was needed.
   */
  private fitDrawing(): boolean {
    const modes = this.model.rod.modes;
    const trusted = this.model.rod.trustedFor(this.rule);
    const size = norm(this.start, modes);
    if (!trusted || size <= trusted.radius) return false;
    const scale = trusted.radius / size;
    for (let j = 0; j < DRAW_SAMPLES; j++) this.drawn[j] *= scale;
    this.start = projectSamples(modes, this.drawn);
    return true;
  }

  /** Makes the drawn samples the starting shape and shows it. */
  private useDrawing(reduced: boolean): void {
    this.start = projectSamples(this.model.rod.modes, this.drawn);
    if (this.fitDrawing()) reduced = true;
    this.simulation = new Simulation(this.model.rod, this.rule, this.start, null);
    this.notice(reduced ? SHAPE_REDUCED : "");
    this.measurePeak();
    this.render();
  }

  /** Adds a bump at a place along the rod, reduced if it would reach beyond the limit. */
  private bump(place: number, amplitude: number): void {
    if (this.status === "stopped" || amplitude === 0) return;
    this.hintDone = true;
    element("hint").hidden = true;
    if (this.status === "drawing") {
      // While a shape is being drawn, a bump is added to the drawing.
      const cap = DRAW_LIMIT;
      let reduced = false;
      for (let j = 0; j < DRAW_SAMPLES; j++) {
        const x = (j + 0.5) / DRAW_SAMPLES;
        const raised = this.drawn[j] + amplitude * Math.exp(-(((x - place) / BUMP_WIDTH) ** 2));
        this.drawn[j] = clamp(raised, cap);
        reduced = reduced || this.drawn[j] !== raised;
      }
      this.useDrawing(reduced);
      return;
    }
    const profile = this.view.profile(this.simulation.state);
    const here = profile[Math.min(profile.length - 1, Math.floor(place * profile.length))];
    let size = amplitude;
    let reduced = false;
    if (Math.abs(here + size) > DISPLAY_RANGE) {
      size = Math.sign(size) * Math.max(0, DISPLAY_RANGE - Math.abs(here));
      reduced = true;
    }
    const modes = this.model.rod.modes;
    const coefficients = bumpCoefficients(modes, place, BUMP_WIDTH, size);
    const trusted = this.model.rod.trustedFor(this.rule);
    if (trusted) {
      // The bump is scaled so that the rod stays where the rules are trusted.
      const share = shareWithin(this.simulation.state, coefficients, modes, trusted.radius);
      if (share < 1) {
        for (let i = 0; i < modes; i++) coefficients[i] *= share;
        size *= share;
        reduced = true;
      }
    }
    this.notice(reduced ? BUMP_REDUCED : "");
    if (size === 0) return;
    this.simulation.bump(coefficients);
    this.bumped = true;
    this.resting = false;
    this.measurePeak();
    this.updateSentence();
    this.render();
  }

  // ---------------------------------------------------------------- the run
  private frame(time: number): void {
    // A slow frame is counted as a tenth of a second at most: the run then takes longer, and its result is the same.
    const elapsed = Math.min(0.1, (time - (this.lastFrame || time)) / 1000);
    this.lastFrame = time;
    if (this.status === "running" && !this.resting) {
      this.debt += elapsed * SPEED;
      const step = this.simulation.step;
      while (this.debt >= step && this.status === "running" && !this.resting) {
        this.simulation.advance();
        this.debt -= step;
        this.recordCounter += 1;
        if (this.recordCounter % RECORD_EVERY === 0) {
          this.view.pushHistory(this.simulation.state, isLight());
          const [blue, orange] = this.simulation.bills();
          this.traces[0].push(blue);
          this.traces[1].push(orange);
        }
        this.checkLimits();
      }
      if (!this.hintDone && this.simulation.time > 1.5 && this.rule !== "none") {
        this.hintDone = true;
        element("hint").hidden = false;
        window.setTimeout(() => (element("hint").hidden = true), 9000);
      }
      this.render();
    }
    if (time - this.lastDescription > 4000) {
      this.lastDescription = time;
      this.describe();
    }
    requestAnimationFrame((next) => this.frame(next));
  }

  private measurePeak(): void {
    const profile = this.view.profile(this.simulation.state);
    let largest = 0;
    for (let j = 0; j < profile.length; j++) largest = Math.max(largest, Math.abs(profile[j]));
    this.peak = largest;
  }

  private checkLimits(): void {
    const wasSettled = this.peak < SETTLED;
    this.measurePeak();
    // Rules that are trusted only near rest stop the run when the rod is too far from rest.
    const trusted = this.model.rod.trustedFor(this.rule);
    const outside = trusted !== null && norm(this.simulation.state, this.simulation.modes) > trusted.pauseRadius;
    if (outside || this.peak > RUNAWAY) {
      this.status = "stopped";
      this.notice(this.rule === "none" ? RAN_AWAY : LEFT_RANGE);
      this.updateStatus();
      this.updateSentence();
      this.describe();
      return;
    }
    if ((this.peak < SETTLED) !== wasSettled) this.updateSentence();
    const [blue, orange] = this.simulation.push;
    if (this.peak < AT_REST && Math.abs(blue) < AT_REST && Math.abs(orange) < AT_REST) this.resting = true;
  }

  private render(): void {
    const mark = this.aiming ? Number(element<HTMLInputElement>("bump-place").value) : null;
    this.view.draw(this.simulation.state, this.simulation.push, isLight(), this.status === "drawing", mark);
    const n = this.simulation.modes;
    const state = this.simulation.state;
    const [blue, orange] = this.simulation.bills();
    element("bill-blue").textContent = blue.toFixed(2);
    element("bill-orange").textContent = orange.toFixed(2);
    element("away-blue").textContent = state[n].toFixed(2);
    element("effort-blue").textContent = state[n + 1].toFixed(2);
    element("away-orange").textContent = state[n + 2].toFixed(2);
    element("effort-orange").textContent = state[n + 3].toFixed(2);
    const top = Math.max(blue, orange, 1e-9) * 1.05;
    drawTrace(element<HTMLCanvasElement>("trace-blue"), this.traces[0], top, "--blue");
    drawTrace(element<HTMLCanvasElement>("trace-orange"), this.traces[1], top, "--orange");
    // The state of the run in full precision, for the automated tests of the page.
    const record = this.record;
    record.rod = this.source.key;
    record.rule = this.rule;
    record.shape = this.shape;
    record.time = String(this.simulation.time);
    record.peak = String(this.peak);
    record.pushBlue = String(this.simulation.push[0]);
    record.pushOrange = String(this.simulation.push[1]);
    record.billBlue = String(blue);
    record.billOrange = String(orange);
  }

  // ---------------------------------------------------------------- words
  private notice(text: string): void {
    const box = element("notice");
    if (box.textContent !== text) box.textContent = text;
    box.hidden = text === "";
  }

  /** The one sentence under the cards. It follows the rules and what has happened in the run. */
  private updateSentence(): void {
    const settled = this.peak < SETTLED;
    let text: string;
    switch (this.rule) {
      case "none":
        if (this.status === "stopped") text = "Nobody steered, so the warm parts of the rod kept getting warmer.";
        else if (settled) text = "This shape fades by itself, because it has no long wave in it. Bump the rod and watch what happens.";
        else text = this.model.unsteered.sentence;
        break;
      case "team":
        text = this.bumped
          ? "Blue and Orange share one bill, so both react to the bump together."
          : "Blue and Orange share one bill, so each also works for the other.";
        break;
      case "rivals":
        text = this.bumped
          ? "Each looks after its own bill, and both react to the bump as it happens."
          : "Each looks after its own bill and reacts to the rod as it is now.";
        break;
      case "plan":
        text = this.bumped
          ? "Blue is following a plan made before the bump, so it does not react to it. Orange knows the plan and still reacts."
          : "Blue is following the schedule it announced for this start. Orange knows the schedule and replies to it.";
        break;
      default:
        text = this.bumped
          ? "Blue committed to a rule, so it reacts to the bump at once."
          : "Blue announced how it will react to the rod, and Orange has adapted to that rule.";
    }
    element("sentence").textContent = text;
  }

  /** Updates the text description of the rod for visitors who do not see the picture. */
  private describe(): void {
    const [blue, orange] = this.simulation.bills();
    let motion: string;
    if (this.status === "drawing") motion = "Waiting for a starting shape.";
    else if (this.status === "stopped") motion = this.rule === "none" ? "The rod ran away and the run has stopped." : "The rod left the valid range and the run has stopped.";
    else if (this.status === "paused") motion = "The run is paused.";
    else if (this.simulation.steps === 0) motion = "The run starts.";
    else if (this.peak < SETTLED) motion = "The rod has settled.";
    else if (Math.abs(this.peak - this.describedPeak) < STILL * this.peak) motion = "The rod is holding still, away from rest.";
    else if (this.peak > this.describedPeak) motion = "The rod is heating up.";
    else motion = "The rod is settling.";
    this.describedPeak = this.peak;
    const text = `${RULE_TEXT[this.rule].label}. ${motion} Blue's bill ${blue.toFixed(1)}, Orange's bill ${orange.toFixed(1)}.`;
    const description = element("rod-description");
    if (description.textContent !== text) description.textContent = text;
  }
}
