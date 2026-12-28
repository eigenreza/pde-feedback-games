// Time integration of a reduced rod model under one set of rules.
//
// The state holds the coefficients of the temperature in the cosine basis,
// followed by four accumulated bills: Blue's cost for the rod being away
// from its target, Blue's effort, then the same two for Orange. One step is
// a fourth-order exponential Runge-Kutta step: the diagonal linear part is
// integrated exactly with coefficients computed in advance for the fixed
// step, and only the remaining terms are approximated.
//
// The integrator knows a rod only through the interface RodModel, and a set
// of rules only through the interface Law. A rod with other laws, or with a
// term that is not linear, is a second implementation of these interfaces.

export type Rule = "none" | "team" | "rivals" | "plan" | "committed";

export const RULES: Rule[] = ["none", "team", "rivals", "plan", "committed"];

/** Coefficients of one exponential Runge-Kutta step for each mode. */
export interface StepperData {
  e_full: number[];
  e_half: number[];
  q: number[];
  f1: number[];
  f2: number[];
  f3: number[];
}

/** The same coefficients for a quantity without linear part, such as a bill. */
export interface CostStepperData {
  q: number;
  f1: number;
  f2: number;
  f3: number;
}

/** How the two pushes follow from the rod during one run. */
export interface Law {
  /**
   * Writes Blue's push and Orange's push for the mode coefficients y.
   * The stage says where in the time step y lives (0: start, 1: middle,
   * 2: end), which a law that depends on time needs.
   */
  evaluate(stage: number, y: Float64Array, out: [number, number]): void;
  /** Moves a law that carries its own clock to the next time step. */
  advance?(): void;
}

/**
 * Where the rules of a rod are trusted. Both numbers are Euclidean norms of
 * the mode coefficients, which is the root mean square of the temperature
 * along the rod. Starts and bumps are kept within `radius`, and a run is
 * stopped beyond `pauseRadius`.
 */
export interface TrustedRange {
  radius: number;
  pauseRadius: number;
}

/** A reduced rod model as the integrator and the page see it. */
export interface RodModel {
  readonly modes: number;
  readonly step: number;
  readonly stepper: StepperData;
  readonly costStepper: CostStepperData;
  /** Cosine coefficients of the two actuator shapes. */
  readonly b1: ArrayLike<number>;
  readonly b2: ArrayLike<number>;
  /** Weights of Orange's bill on pairs of mode coefficients, row by row. */
  readonly q2: Float64Array;
  /** Prices of effort: r for a player's own push, s for the other player's. */
  readonly r1: number;
  readonly r2: number;
  readonly s1: number;
  readonly s2: number;
  /** Where a set of rules of this rod is trusted, or null when its laws need no such range. */
  trustedFor(rule: Rule): TrustedRange | null;
  /**
   * Adds to `out` the part of the rate of the mode coefficients that is
   * neither the exact linear part nor a push. Absent for a linear rod.
   */
  reaction?(y: Float64Array, out: Float64Array): void;
  /**
   * Whether this rod has a law for the rules and the start. `preset` names
   * a starting shape that was known in advance, and is null for a shape
   * the visitor drew.
   */
  hasLaw(rule: Rule, preset: string | null): boolean;
  /** The law of a set of rules for a run from the given start. */
  law(rule: Rule, start: ArrayLike<number>, preset: string | null): Law;
}

const BILLS = 4;

/** Euclidean norm of the first `length` entries. */
export function norm(values: ArrayLike<number>, length: number): number {
  let sum = 0;
  for (let i = 0; i < length; i++) sum += values[i] * values[i];
  return Math.sqrt(sum);
}

/**
 * The largest share of a bump, between 0 and 1, that keeps the norm of the
 * bumped state within `radius`. A bump that brings a state from outside
 * the radius closer to rest is kept whole.
 */
export function shareWithin(state: ArrayLike<number>, bump: ArrayLike<number>, length: number, radius: number): number {
  let stateSquared = 0;
  let product = 0;
  let bumpSquared = 0;
  for (let i = 0; i < length; i++) {
    stateSquared += state[i] * state[i];
    product += state[i] * bump[i];
    bumpSquared += bump[i] * bump[i];
  }
  const bumpedSquared = stateSquared + 2 * product + bumpSquared;
  if (bumpedSquared <= Math.max(radius * radius, stateSquared)) return 1;
  if (stateSquared >= radius * radius || bumpSquared === 0) return 0;
  // The positive root of |state + share * bump|^2 = radius^2.
  const share = (-product + Math.sqrt(product * product + bumpSquared * (radius * radius - stateSquared))) / bumpSquared;
  return Math.max(0, Math.min(1, share));
}

export class Simulation {
  readonly modes: number;
  readonly rule: Rule;
  readonly step: number;
  /** Mode coefficients followed by the four accumulated bills. */
  readonly state: Float64Array;
  steps = 0;
  /** Last controls evaluated at a step boundary: Blue's, then Orange's. */
  readonly push: [number, number] = [0, 0];

  private readonly model: RodModel;
  private readonly law: Law;
  private readonly eFull: Float64Array;
  private readonly eHalf: Float64Array;
  private readonly q: Float64Array;
  private readonly f1: Float64Array;
  private readonly f2: Float64Array;
  private readonly f3: Float64Array;
  private readonly g: Float64Array[];
  private readonly a: Float64Array;
  private readonly b: Float64Array;
  private readonly c: Float64Array;
  private readonly controls: [number, number] = [0, 0];

  constructor(model: RodModel, rule: Rule, start: ArrayLike<number>, preset: string | null = null) {
    const n = model.modes;
    const size = n + BILLS;
    this.model = model;
    this.modes = n;
    this.rule = rule;
    this.step = model.step;
    const extend = (values: number[], tail: number) => {
      const out = new Float64Array(size).fill(tail);
      out.set(values);
      return out;
    };
    this.eFull = extend(model.stepper.e_full, 1);
    this.eHalf = extend(model.stepper.e_half, 1);
    this.q = extend(model.stepper.q, model.costStepper.q);
    this.f1 = extend(model.stepper.f1, model.costStepper.f1);
    this.f2 = extend(model.stepper.f2, model.costStepper.f2);
    this.f3 = extend(model.stepper.f3, model.costStepper.f3);
    this.state = new Float64Array(size);
    for (let i = 0; i < n; i++) this.state[i] = start[i];
    this.g = [0, 1, 2, 3].map(() => new Float64Array(size));
    this.a = new Float64Array(size);
    this.b = new Float64Array(size);
    this.c = new Float64Array(size);
    this.law = model.law(rule, this.state.subarray(0, n), preset);
    this.readPush();
  }

  get time(): number {
    return this.steps * this.step;
  }

  /** Blue's and Orange's total bills. */
  bills(): [number, number] {
    const n = this.modes;
    return [this.state[n] + this.state[n + 1], this.state[n + 2] + this.state[n + 3]];
  }

  /** Adds a disturbance to the rod. A law that is a schedule is not changed by it. */
  bump(coefficients: ArrayLike<number>): void {
    for (let i = 0; i < this.modes; i++) this.state[i] += coefficients[i];
    this.readPush();
  }

  /** Stores the pushes at the start of the current step, for the page to show. */
  private readPush(): void {
    this.law.evaluate(0, this.state, this.controls);
    this.push[0] = this.controls[0];
    this.push[1] = this.controls[1];
  }

  private rate(stage: number, y: Float64Array, out: Float64Array): void {
    const n = this.modes;
    const model = this.model;
    this.law.evaluate(stage, y, this.controls);
    const u1 = this.controls[0];
    const u2 = this.controls[1];
    let own = 0;
    let weighted = 0;
    for (let i = 0; i < n; i++) {
      out[i] = model.b1[i] * u1 + model.b2[i] * u2;
      own += y[i] * y[i];
      let rowSum = 0;
      const row = i * n;
      for (let j = 0; j < n; j++) rowSum += model.q2[row + j] * y[j];
      weighted += y[i] * rowSum;
    }
    if (model.reaction) model.reaction(y, out);
    out[n] = own;
    out[n + 1] = model.r1 * u1 * u1 + model.s1 * u2 * u2;
    out[n + 2] = weighted;
    out[n + 3] = model.r2 * u2 * u2 + model.s2 * u1 * u1;
  }

  /** Advances the rod by one time step. */
  advance(): void {
    const size = this.state.length;
    const x = this.state;
    const [g1, g2, g3, g4] = this.g;
    this.rate(0, x, g1);
    for (let i = 0; i < size; i++) this.a[i] = this.eHalf[i] * x[i] + this.q[i] * g1[i];
    this.rate(1, this.a, g2);
    for (let i = 0; i < size; i++) this.b[i] = this.eHalf[i] * x[i] + this.q[i] * g2[i];
    this.rate(1, this.b, g3);
    for (let i = 0; i < size; i++) this.c[i] = this.eHalf[i] * this.a[i] + this.q[i] * (2 * g3[i] - g1[i]);
    this.rate(2, this.c, g4);
    for (let i = 0; i < size; i++) {
      x[i] = this.eFull[i] * x[i] + this.f1[i] * g1[i] + 2 * this.f2[i] * (g2[i] + g3[i]) + this.f3[i] * g4[i];
    }
    this.steps += 1;
    // The end of this step is the start of the next one.
    this.law.advance?.();
    this.readPush();
  }
}
