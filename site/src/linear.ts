// The linear rod: the data file that describes it, and its five sets of rules.
//
// Team, Rivals and "Blue commits to a rule" are matrix gains: each push is a
// fixed weighted sum of the mode coefficients. "Blue announces a plan" gives
// Blue a function of time that is fixed by the starting profile, and gives
// Orange a reply that reads both the rod and the plan.

import { CostStepperData, Law, RodModel, Rule, StepperData } from "./sim";

/** The description of a reduced rod model that the data files of both rods share. */
export interface ModelData {
  modes: number;
  nu: number;
  gamma: number;
  kappa: number;
  leader_interval: [number, number];
  follower_interval: [number, number];
  follower_region: [number, number];
  tau: number;
  eigenvalues: number[];
  b1: number[];
  b2: number[];
  q2: number[][];
  r1: number;
  r2: number;
  s1: number;
  s2: number;
}

export interface PlayData {
  model: ModelData;
  ensemble_exponent: number;
  leader_modes: number;
  step: number;
  stepper: StepperData;
  cost_stepper: CostStepperData;
  rules: {
    team: { k1: number[]; k2: number[] };
    rivals: { k1: number[]; k2: number[] };
    committed: { k1: number[]; k2: number[] };
    plan: { half_step: number[][]; c1: number[]; state_gain: number[]; plan_gain: number[] };
  };
  profiles: Record<string, number[]>;
  default_profile: string;
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>, length: number): number {
  let sum = 0;
  for (let i = 0; i < length; i++) sum += a[i] * b[i];
  return sum;
}

/** Nobody pushes. */
export const NO_PUSH: Law = {
  evaluate(_stage, _y, out) {
    out[0] = 0;
    out[1] = 0;
  },
};

/** Each push is minus a fixed weighted sum of the mode coefficients. */
class GainLaw implements Law {
  private readonly k1: Float64Array;
  private readonly k2: Float64Array;

  constructor(k1: number[], k2: number[]) {
    this.k1 = Float64Array.from(k1);
    this.k2 = Float64Array.from(k2);
  }

  evaluate(_stage: number, y: Float64Array, out: [number, number]): void {
    const n = this.k1.length;
    out[0] = -dot(this.k1, y, n);
    out[1] = -dot(this.k2, y, n);
  }
}

/**
 * Blue follows a schedule and Orange replies to it.
 *
 * The plan is fixed by the starting profile: its internal state starts at
 * (start, 0) and then evolves on its own, whatever happens to the rod.
 * Three copies of that state are kept, for the start, the middle and the
 * end of the current time step.
 */
class PlanLaw implements Law {
  private readonly modes: number;
  private readonly halfStep: Float64Array;
  private readonly c1: number[];
  private readonly stateGain: number[];
  private readonly planGain: number[];
  private zeta: Float64Array[];

  constructor(plan: PlayData["rules"]["plan"], start: ArrayLike<number>, modes: number) {
    this.modes = modes;
    this.halfStep = Float64Array.from(plan.half_step.flat());
    this.c1 = plan.c1;
    this.stateGain = plan.state_gain;
    this.planGain = plan.plan_gain;
    const first = new Float64Array(2 * modes);
    for (let i = 0; i < modes; i++) first[i] = start[i];
    this.zeta = [first, new Float64Array(2 * modes), new Float64Array(2 * modes)];
    this.fill(0);
    this.fill(1);
  }

  /** Computes the plan's state half a step after the copy `from`. */
  private fill(from: number): void {
    const size = 2 * this.modes;
    const source = this.zeta[from];
    const target = this.zeta[from + 1];
    const matrix = this.halfStep;
    for (let i = 0; i < size; i++) {
      let sum = 0;
      const row = i * size;
      for (let j = 0; j < size; j++) sum += matrix[row + j] * source[j];
      target[i] = sum;
    }
  }

  evaluate(stage: number, y: Float64Array, out: [number, number]): void {
    const n = this.modes;
    const zeta = this.zeta[stage];
    out[0] = dot(this.c1, zeta, 2 * n);
    out[1] = -dot(this.stateGain, y, n) - dot(this.planGain, zeta, 2 * n);
  }

  advance(): void {
    const [first, middle, last] = this.zeta;
    this.zeta = [last, middle, first];
    this.fill(0);
    this.fill(1);
  }
}

export class LinearRod implements RodModel {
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
  private readonly data: PlayData;

  constructor(data: PlayData) {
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
  }

  /** The model is linear, so its rules are exact for every state. */
  trustedFor(_rule: Rule): null {
    return null;
  }

  /** Every rule of the linear rod exists for every start. */
  hasLaw(): boolean {
    return true;
  }

  law(rule: Rule, start: ArrayLike<number>): Law {
    if (rule === "none") return NO_PUSH;
    if (rule === "plan") return new PlanLaw(this.data.rules.plan, start, this.modes);
    const gains = this.data.rules[rule];
    return new GainLaw(gains.k1, gains.k2);
  }
}
