// The numbers of the page How it is computed, read from its data file: the
// charts, the generated sentences, and the facts that the fixed sentences
// rely on.

import { formatTick, LineSpec } from "./chart-math";
import { kernelCurve } from "./compare-facts";

export interface DescentStep {
  /** Blue's rule at this step, as coefficients of the first wave shapes. */
  k1: number[];
  blue: number;
  orange: number;
  slope: number;
}

export interface Refinement {
  modes: number;
  k1: number[];
  k2: number[];
  blue: number;
  orange: number;
  /** Distance of Blue's and of Orange's curve to those of the size before, relative to their own size. */
  change: [number, number] | null;
}

export interface SlicePoint {
  a: number;
  b: number;
  measured: number;
  surface: number;
  quadratic: number;
}

export interface Check {
  start_factor: number;
  iterations: number;
  converged: boolean;
  known_bill: number;
  found_bill: number;
  rule_digits: number;
  bill_digits: number;
  passed: boolean;
  penalty?: number;
  slope_digits?: number;
}

export type CheckKey = "one_controller" | "team" | "opponents";

export interface MethodData {
  ensemble_exponent: number;
  weights: string;
  leader_interval: [number, number];
  follower_interval: [number, number];
  descent: { modes: number; leader_modes: number; rivals: [number, number]; rivals_k1: number[]; steps: DescentStep[]; riccati_solves: number };
  refinement: Refinement[];
  slice: {
    modes: number;
    kappa: number;
    degree: number;
    axes: [number, number];
    radius: number;
    trusted_radius: number;
    /** The surface on the slice: power of a, power of b, coefficient. */
    terms: [number, number, number][];
    points: SlicePoint[];
    bill_time: number;
    largest_difference: number;
    largest_difference_quadratic: number;
  };
  checks: Record<CheckKey, Check> & { modes: number; gain_digits_required: number; bill_digits_required: number };
}

export const LOOP = ["Blue proposes a rule", "Orange finds its best reply", "Both bills are computed", "Blue improves the rule"];

/** A range that holds all the curves, with a little room, so that an axis stays fixed while a curve moves. */
function commonRange(curves: [number, number][][]): [number, number] {
  const values = curves.flat().map((point) => point[1]);
  const low = Math.min(...values, 0);
  const high = Math.max(...values, 0);
  const pad = (high - low) * 0.06;
  return [low - pad, high + pad];
}

// ---------------------------------------------------------------- the loop
export function lastStep(data: MethodData): number {
  return data.descent.steps.length - 1;
}

/** Blue's average bill at every step, with the current step ringed. */
export function billChart(data: MethodData, step: number): LineSpec {
  return {
    kind: "lines",
    x: { label: "step", log: false },
    y: { label: "Blue's average bill", log: false, decimals: 4 },
    series: [{ label: "Blue's average bill", who: "blue", dash: false, points: data.descent.steps.map((entry, index) => [index, entry.blue]) }],
    highlight: step,
  };
}

/** Blue's rule between two steps: at 2.5 it is halfway from step 2 to step 3. */
export function ruleBetween(data: MethodData, position: number): number[] {
  const steps = data.descent.steps;
  const from = Math.max(0, Math.min(steps.length - 1, Math.floor(position)));
  const to = Math.min(steps.length - 1, from + 1);
  const share = Math.max(0, Math.min(1, position - from));
  return steps[from].k1.map((value, index) => value + (steps[to].k1[index] - value) * share);
}

/** Blue's rule at or between steps of the loop as a curve along the rod, next to the rule the loop starts from. */
export function ruleChart(data: MethodData, position: number): LineSpec {
  const steps = data.descent.steps;
  return {
    kind: "lines",
    x: { label: "place along the rod", log: false, range: [0, 1] },
    y: { label: "how strongly Blue reacts", log: false, range: commonRange(steps.map((entry) => kernelCurve(entry.k1))) },
    series: [
      { label: "Blue's rule at this step", who: "blue", dash: false, curve: true, points: kernelCurve(ruleBetween(data, position)) },
      { label: "The rule the loop starts from", who: "blue", dash: true, curve: true, points: kernelCurve(steps[0].k1) },
    ],
    bands: [{ from: data.leader_interval[0], to: data.leader_interval[1], who: "blue" }],
  };
}

function bill(value: number): string {
  return value.toFixed(4);
}

/** Both average bills at a step, next to what the two pay as rivals. */
export function stepSentence(data: MethodData, step: number): string {
  const entry = data.descent.steps[step];
  const [blue, orange] = data.descent.rivals;
  return `Step ${step} of ${lastStep(data)}. Blue's average bill is ${bill(entry.blue)} and Orange's is ${bill(entry.orange)}. As rivals they pay ${bill(blue)} and ${bill(orange)}.`;
}

// ---------------------------------------------------------------- more wave shapes
/** Both players' rules as curves along the rod, for one of the sizes of the description. */
export function refinementChart(data: MethodData, index: number): LineSpec {
  const entry = data.refinement[index];
  const range = commonRange(data.refinement.flatMap((row) => [kernelCurve(row.k1), kernelCurve(row.k2)]));
  return {
    kind: "lines",
    x: { label: "place along the rod", log: false, range: [0, 1] },
    y: { label: "how strongly the player reacts", log: false, range },
    series: [
      { label: "Blue's rule", who: "blue", dash: false, curve: true, points: kernelCurve(entry.k1) },
      { label: "Orange's rule", who: "orange", dash: false, curve: true, points: kernelCurve(entry.k2) },
    ],
    bands: [
      { from: data.leader_interval[0], to: data.leader_interval[1], who: "blue" },
      { from: data.follower_interval[0], to: data.follower_interval[1], who: "orange" },
    ],
  };
}

/** A share as a percentage with two leading digits. */
function share(value: number): string {
  return formatTick(Number((value * 100).toPrecision(2)));
}

/** How far both curves moved from the size before. */
export function refinementSentence(data: MethodData, index: number): string {
  const entry = data.refinement[index];
  if (entry.change === null) return `With ${entry.modes} wave shapes the description of the rod is at its coarsest. Move the slider to add wave shapes.`;
  const before = data.refinement[index - 1].modes;
  return `From ${before} to ${entry.modes} wave shapes, Blue's curve moves by ${share(entry.change[0])} percent of its size and Orange's by ${share(entry.change[1])} percent.`;
}

// ---------------------------------------------------------------- the surface
/** The surface of the slice at the state with the amounts a and b of its two wave shapes. */
export function surfaceAt(terms: [number, number, number][], a: number, b: number): number {
  let value = 0;
  for (const [i, j, coefficient] of terms) value += coefficient * a ** i * b ** j;
  return value;
}

/** The largest value that the picture has to show: of the surface on the edge of the disk and of the measured bills. */
export function sliceTop(data: MethodData): number {
  const { terms, radius, points } = data.slice;
  let top = Math.max(...points.map((point) => Math.max(point.measured, point.surface)));
  for (let index = 0; index < 360; index++) {
    const angle = (index * Math.PI) / 180;
    top = Math.max(top, surfaceAt(terms, radius * Math.cos(angle), radius * Math.sin(angle)));
  }
  return top;
}

export function sliceSentence(data: MethodData): string {
  const slice = data.slice;
  return (
    `The surface is a polynomial of degree ${slice.degree}. At the ${slice.points.length} states with a dot it differs from the measured bill by at most ${share(slice.largest_difference)} percent. ` +
    `Its part of degree two alone, which is all there is for the simple rod, differs by up to ${share(slice.largest_difference_quadratic)} percent.`
  );
}

// ---------------------------------------------------------------- known answers
export const CHECKS: { key: CheckKey; label: string; setting: string; answer: string }[] = [
  { key: "one_controller", label: "One controller", setting: "With Orange switched off", answer: "the rule that is best for a single controller" },
  { key: "team", label: "Team", setting: "When both players pay one shared bill", answer: "Blue's part of the team's rule" },
  { key: "opponents", label: "Pure opponents", setting: "When Orange gains what Blue loses", answer: "Blue's rule at the saddle point" },
];

/** What a tile says: the known answer and the number of digits to which the loop reproduces it. */
export function checkSentence(data: MethodData, key: CheckKey): string {
  const entry = CHECKS.find((check) => check.key === key)!;
  const check = data.checks[key];
  if (!check.passed) return `${entry.setting}, the known answer is ${entry.answer}. The loop does not reproduce it to the required number of digits.`;
  return `${entry.setting}, the known answer is ${entry.answer}. The loop reproduces the rule to ${check.rule_digits} digits and Blue's bill to ${check.bill_digits} digits.`;
}

/**
 * The facts that the fixed sentences of the page state. Each must be true
 * for the text to be true.
 */
export function methodFacts(data: MethodData): Record<string, boolean> {
  const steps = data.descent.steps;
  const last = steps[steps.length - 1];
  const [blue, orange] = data.descent.rivals;
  const changes = data.refinement.filter((row) => row.change !== null).map((row) => row.change!);
  return {
    "the loop starts next to what the two pay as rivals": Math.abs(steps[0].blue - blue) < 1e-4 * blue && Math.abs(steps[0].orange - orange) < 1e-4 * orange,
    "Blue's bill does not rise at any step": steps.every((entry, index) => index === 0 || entry.blue <= steps[index - 1].blue * (1 + 1e-12)),
    "Blue ends below what it pays as a rival": last.blue < blue,
    "Orange ends above what it pays as a rival": last.orange > orange,
    "the loop ends where its slope has vanished": last.slope < 1e-8,
    "Blue's rule uses the same wave shapes at every size": data.refinement.every((row) => row.k1.length === data.descent.leader_modes),
    "the size of the Play page is among the sizes shown": data.refinement.some((row) => row.modes === data.descent.modes),
    "both curves move less each time wave shapes are added": changes.every((change, index) => index === 0 || (change[0] < changes[index - 1][0] && change[1] < changes[index - 1][1])),
    "both curves move by less than a tenth of a percent after the first size": changes.every((change) => change[0] < 1e-3 && change[1] < 1e-3),
    "the surface is nearer to the measured bills than its part of degree two": data.slice.largest_difference < data.slice.largest_difference_quadratic,
    "every dot lies inside the range where the rules are trusted": data.slice.radius <= data.slice.trusted_radius,
    "the loop reproduces all three known answers": CHECKS.every((check) => data.checks[check.key].passed),
  };
}
