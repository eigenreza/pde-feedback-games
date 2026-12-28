// The cubic rod: the data file that describes it, and its five sets of rules.
//
// The model has the linear part of the linear rod and, in addition, a cubic
// term that holds the temperature back. Team, Rivals and "Blue commits to a
// rule" are polynomial laws in the mode coefficients. "Blue announces a
// plan" is a schedule that was computed in advance for each preset starting
// profile and is stored on a time grid.

import { ModelData, NO_PUSH } from "./linear";
import { basisAt, midpoints, synthesize } from "./shapes";
import { CostStepperData, Law, RodModel, Rule, StepperData, TrustedRange } from "./sim";

/**
 * A polynomial in the mode coefficients x. Entry m of `monomials` lists the
 * indices of one product, repeated for powers, and the polynomial is the
 * sum over m of coefficients[m] times the product of x[i] over these indices.
 */
export interface StoredLaw {
  monomials: number[][];
  coefficients: number[];
}

/** One plan on its time grid: the two pushes, the planned state, and the change of Orange's gain. */
export interface PlanSchedule {
  u1: number[];
  u2: number[];
  path: number[][];
  /** Rows after the last stored one are zero. */
  gain_change: number[][];
}

export interface PlanData {
  available: boolean;
  horizon: number;
  /** Number of time steps that the plan covers. */
  steps: number;
  /** Number of time steps between two grid times. */
  grid_every: number;
  gain: number[];
  schedules: Record<string, PlanSchedule>;
}

export interface CubicData {
  model: ModelData & { cubic_points: number };
  step: number;
  stepper: StepperData;
  cost_stepper: CostStepperData;
  rules: {
    team: { u1: StoredLaw; u2: StoredLaw };
    rivals: { u1: StoredLaw; u2: StoredLaw };
    committed: { u1: StoredLaw; u2: StoredLaw };
    plan: PlanData;
  };
  profiles: Record<string, number[]>;
  default_profile: string;
  trusted: {
    radius: number;
    pause_radius: number;
    rules: Rule[];
    test: {
      radii: number[];
      directions: number;
      reoptimized_directions: number;
      time: number;
      settle_factor: number;
      growth_limit: number;
      reoptimization_gain_limit: number;
      margin: number;
    };
  };
  bills: Record<Rule, Record<string, [number, number] | null>>;
  bill_time: number;
}

/** The value of a stored polynomial at x, term by term as it is defined. */
export function evaluateStored(law: StoredLaw, x: ArrayLike<number>): number {
  let total = 0;
  for (let m = 0; m < law.monomials.length; m++) {
    let product = law.coefficients[m];
    for (const index of law.monomials[m]) product *= x[index];
    total += product;
  }
  return total;
}

/**
 * A stored polynomial in a form that is fast to evaluate.
 *
 * The terms of degree one are a dense vector. The terms of degree three are
 * nested: x[i] times a sum over j of x[j] times a sum over k of c x[k], so
 * that a term costs one multiplication and not three. Terms of any other
 * degree are kept as they are stored.
 */
export class Polynomial {
  /** Number of stored terms, and the highest degree among them. */
  readonly terms: number;
  readonly degree: number;

  private readonly linear: Float64Array;
  private readonly first: Int32Array;
  /** For each first index, where its second indices end. */
  private readonly firstEnd: Int32Array;
  private readonly second: Int32Array;
  /** For each pair of first and second index, where its third indices end. */
  private readonly secondEnd: Int32Array;
  private readonly third: Int32Array;
  private readonly coefficient: Float64Array;
  private readonly rest: StoredLaw;

  constructor(law: StoredLaw, modes: number) {
    this.terms = law.monomials.length;
    this.degree = law.monomials.reduce((highest, indices) => Math.max(highest, indices.length), 0);
    this.linear = new Float64Array(modes);
    const cubic: { indices: number[]; value: number }[] = [];
    this.rest = { monomials: [], coefficients: [] };
    law.monomials.forEach((indices, m) => {
      const value = law.coefficients[m];
      if (indices.length === 1) this.linear[indices[0]] += value;
      else if (indices.length === 3) cubic.push({ indices: [...indices].sort((a, b) => a - b), value });
      else {
        this.rest.monomials.push(indices);
        this.rest.coefficients.push(value);
      }
    });
    cubic.sort((a, b) => a.indices[0] - b.indices[0] || a.indices[1] - b.indices[1] || a.indices[2] - b.indices[2]);
    const first: number[] = [];
    const firstEnd: number[] = [];
    const second: number[] = [];
    const secondEnd: number[] = [];
    this.third = new Int32Array(cubic.length);
    this.coefficient = new Float64Array(cubic.length);
    cubic.forEach((term, position) => {
      const [i, j, k] = term.indices;
      const sameFirst = first.length > 0 && first[first.length - 1] === i;
      if (!sameFirst) {
        first.push(i);
        firstEnd.push(second.length);
      }
      if (!sameFirst || second[second.length - 1] !== j) {
        second.push(j);
        secondEnd.push(position);
      }
      firstEnd[firstEnd.length - 1] = second.length;
      secondEnd[secondEnd.length - 1] = position + 1;
      this.third[position] = k;
      this.coefficient[position] = term.value;
    });
    this.first = Int32Array.from(first);
    this.firstEnd = Int32Array.from(firstEnd);
    this.second = Int32Array.from(second);
    this.secondEnd = Int32Array.from(secondEnd);
  }

  evaluate(x: ArrayLike<number>): number {
    const linear = this.linear;
    let total = 0;
    for (let i = 0; i < linear.length; i++) total += linear[i] * x[i];
    const { first, firstEnd, second, secondEnd, third, coefficient } = this;
    let pair = 0;
    let term = 0;
    for (let a = 0; a < first.length; a++) {
      let overSecond = 0;
      for (const pairEnd = firstEnd[a]; pair < pairEnd; pair++) {
        let overThird = 0;
        for (const termEnd = secondEnd[pair]; term < termEnd; term++) overThird += coefficient[term] * x[third[term]];
        overSecond += x[second[pair]] * overThird;
      }
      total += x[first[a]] * overSecond;
    }
    return this.rest.monomials.length === 0 ? total : total + evaluateStored(this.rest, x);
  }
}

/** Each push is a polynomial in the mode coefficients. */
class PolynomialLaw implements Law {
  constructor(
    private readonly u1: Polynomial,
    private readonly u2: Polynomial,
  ) {}

  evaluate(_stage: number, y: Float64Array, out: [number, number]): void {
    out[0] = this.u1.evaluate(y);
    out[1] = this.u2.evaluate(y);
  }
}

/** A plan with its numbers in flat arrays, one row per grid time. */
interface Schedule {
  u1: Float64Array;
  u2: Float64Array;
  path: Float64Array;
  change: Float64Array;
}

/**
 * Blue follows a stored schedule and Orange replies to it.
 *
 * The schedule is fixed by the preset starting profile. Between two grid
 * times every stored quantity is interpolated linearly. Orange's push is
 * its planned push, corrected in proportion to the distance of the rod from
 * the planned state. Once the plan has ended Blue's push is zero and Orange
 * uses its fixed gain alone. The law counts the time steps itself, and a
 * step uses one of the two forms for all of its stages.
 */
export class ScheduleLaw implements Law {
  private index = 0;
  private readonly span: number;

  constructor(
    private readonly plan: PlanData,
    private readonly schedule: Schedule,
    private readonly modes: number,
  ) {
    // The stage number counts half steps, so one grid interval spans twice as many stages as steps.
    this.span = 2 * plan.grid_every;
  }

  evaluate(stage: number, y: Float64Array, out: [number, number]): void {
    const n = this.modes;
    const gain = this.plan.gain;
    if (this.index >= this.plan.steps) {
      let reply = 0;
      for (let j = 0; j < n; j++) reply -= gain[j] * y[j];
      out[0] = 0;
      out[1] = reply;
      return;
    }
    const { u1, u2, path, change } = this.schedule;
    const number = 2 * this.index + stage;
    const i = Math.floor(number / this.span);
    const rest = number - i * this.span;
    const row = i * n;
    if (rest === 0) {
      let reply = u2[i];
      for (let j = 0; j < n; j++) reply -= (gain[j] + change[row + j]) * (y[j] - path[row + j]);
      out[0] = u1[i];
      out[1] = reply;
      return;
    }
    const w = rest / this.span;
    const next = row + n;
    let reply = (1 - w) * u2[i] + w * u2[i + 1];
    for (let j = 0; j < n; j++) {
      const planned = (1 - w) * path[row + j] + w * path[next + j];
      const gainChange = (1 - w) * change[row + j] + w * change[next + j];
      reply -= (gain[j] + gainChange) * (y[j] - planned);
    }
    out[0] = (1 - w) * u1[i] + w * u1[i + 1];
    out[1] = reply;
  }

  advance(): void {
    this.index += 1;
  }
}

export class CubicRod implements RodModel {
  readonly modes: number;
  readonly step: number;
  readonly stepper: StepperData;
  readonly costStepper: CostStepperData;
  readonly b1: number[];
  readonly b2: number[];
  readonly q2: Float64Array;
  readonly r1: number;
  readonly r2: number;
  readonly s1: number;
  readonly s2: number;

  private readonly data: CubicData;
  private readonly kappa: number;
  /** Values of the cosine shapes at the midpoints where the cubic term is evaluated. */
  private readonly basis: Float64Array[];
  private readonly values: Float64Array;
  private readonly laws = new Map<Rule, PolynomialLaw>();
  private readonly schedules = new Map<string, Schedule>();

  constructor(data: CubicData) {
    const model = data.model;
    this.data = data;
    this.modes = model.modes;
    this.step = data.step;
    this.stepper = data.stepper;
    this.costStepper = data.cost_stepper;
    this.b1 = model.b1;
    this.b2 = model.b2;
    this.q2 = Float64Array.from(model.q2.flat());
    this.r1 = model.r1;
    this.r2 = model.r2;
    this.s1 = model.s1;
    this.s2 = model.s2;
    this.kappa = model.kappa;
    this.basis = basisAt(model.modes, midpoints(model.cubic_points));
    this.values = new Float64Array(model.cubic_points);
  }

  /**
   * Subtracts from `out` the cubic term: the cube of the temperature at the
   * midpoints, projected back onto the cosine shapes by the midpoint rule.
   */
  reaction(y: Float64Array, out: Float64Array): void {
    const values = synthesize(y, this.basis, this.values);
    const count = values.length;
    for (let j = 0; j < count; j++) values[j] = values[j] * values[j] * values[j];
    const scale = this.kappa / count;
    for (let k = 0; k < this.modes; k++) {
      const shape = this.basis[k];
      let sum = 0;
      for (let j = 0; j < count; j++) sum += shape[j] * values[j];
      out[k] -= scale * sum;
    }
  }

  /** The polynomial laws are trusted near rest only. The other rules need no range. */
  trustedFor(rule: Rule): TrustedRange | null {
    const trusted = this.data.trusted;
    return trusted.rules.includes(rule) ? { radius: trusted.radius, pauseRadius: trusted.pause_radius } : null;
  }

  /** A plan exists only for the preset starting profiles, for which it was computed in advance. */
  hasLaw(rule: Rule, preset: string | null): boolean {
    if (rule !== "plan") return true;
    const plan = this.data.rules.plan;
    return plan.available && preset !== null && preset in plan.schedules;
  }

  law(rule: Rule, _start: ArrayLike<number>, preset: string | null): Law {
    if (rule === "none") return NO_PUSH;
    if (rule === "plan") {
      if (preset === null || !this.hasLaw(rule, preset)) throw new Error("no plan is stored for this start");
      return new ScheduleLaw(this.data.rules.plan, this.schedule(preset), this.modes);
    }
    let law = this.laws.get(rule);
    if (!law) {
      const stored = this.data.rules[rule];
      law = new PolynomialLaw(new Polynomial(stored.u1, this.modes), new Polynomial(stored.u2, this.modes));
      this.laws.set(rule, law);
    }
    return law;
  }

  /** The two polynomials of a set of rules, for the description of the rod. */
  polynomials(rule: "team" | "rivals" | "committed"): [Polynomial, Polynomial] {
    const stored = this.data.rules[rule];
    return [new Polynomial(stored.u1, this.modes), new Polynomial(stored.u2, this.modes)];
  }

  /** The stored plan of a preset profile, in flat arrays. It is unpacked when it is first used. */
  private schedule(preset: string): Schedule {
    let schedule = this.schedules.get(preset);
    if (!schedule) {
      const stored = this.data.rules.plan.schedules[preset];
      const n = this.modes;
      const change = new Float64Array(stored.path.length * n);
      stored.gain_change.forEach((row, i) => change.set(row, i * n));
      schedule = {
        u1: Float64Array.from(stored.u1),
        u2: Float64Array.from(stored.u2),
        path: Float64Array.from(stored.path.flat()),
        change,
      };
      this.schedules.set(preset, schedule);
    }
    return schedule;
  }
}
