// The numbers of the Compare page, read from its data file: the charts, the
// generated sentences, and the facts that the fixed sentences rely on.

import { BarGroup, BarSpec, formatNumber, LineSpec, Series } from "./chart-math";

/** Blue's bill, then Orange's. */
export type Bills = [number, number];

export type RuleKey = "none" | "team" | "rivals" | "plan" | "committed";
export type Expectation = "smooth" | "rough";
/** A preset starting shape by its short name, or the average over many shapes. */
export type Start = string | "average";

interface WithBump {
  without: Bills;
  with: Bills;
}

export interface CompareData {
  modes: number;
  weights: string;
  leader_modes: number;
  leader_interval: [number, number];
  follower_interval: [number, number];
  ensemble_exponents: Record<Expectation, number>;
  default_profile: string;
  /** Bills under each set of rules; null where the rod runs away. */
  bills: { average: Record<RuleKey, Bills | null>; shapes: Record<string, Record<RuleKey, Bills | null>> };
  expects: {
    rules: Record<Expectation, { k1: number[]; kernel_norm: number }>;
    rivals_k1: number[];
    /** By rule, then by the kind of start the average is taken over. */
    average: Record<Expectation | "rivals", Record<Expectation, Bills>>;
    shapes: Record<Expectation | "rivals", Record<string, Bills>>;
    /** Both rules and the rivals on starts in which every wave shape has the same variance. */
    flat: { exponent: number; average: Record<Expectation | "rivals", Bills> };
  };
  bump: {
    time: number;
    center: number;
    standard_deviation: number;
    size_over_norm_of_start: number;
    average: Record<RuleKey, WithBump | null>;
    shapes: Record<string, Record<RuleKey, WithBump | null>>;
    schedules: { bounded_after_bump: boolean; bump_on_growing_modes: number; growing_modes: number; largest_growth_rate: number };
  };
}

export const RULES: { key: RuleKey; label: string }[] = [
  { key: "none", label: "No one steers" },
  { key: "team", label: "Team" },
  { key: "rivals", label: "Rivals" },
  { key: "plan", label: "Blue announces a plan" },
  { key: "committed", label: "Blue commits to a rule" },
];

export const SHAPES: { key: string; label: string }[] = [
  { key: "one-hump", label: "One hump" },
  { key: "two-humps", label: "Two humps" },
  { key: "tilt", label: "Tilt" },
  { key: "ripple", label: "Ripple" },
];

export const RUNS_AWAY = "runs away";

export function startLabel(start: Start): string {
  if (start === "average") return "Average over many shapes";
  return SHAPES.find((shape) => shape.key === start)?.label ?? start;
}

function pair(label: string, bills: Bills | null, marks?: Bills): BarGroup {
  if (bills === null) {
    return { label, bars: [{ who: "blue", value: null, note: RUNS_AWAY }, { who: "orange", value: null, note: RUNS_AWAY }] };
  }
  return {
    label,
    bars: [
      { who: "blue", value: bills[0], ...(marks ? { mark: marks[0] } : {}) },
      { who: "orange", value: bills[1], ...(marks ? { mark: marks[1] } : {}) },
    ],
  };
}

export function billsFor(data: CompareData, start: Start): Record<RuleKey, Bills | null> {
  return start === "average" ? data.bills.average : data.bills.shapes[start];
}

function bumpFor(data: CompareData, start: Start): Record<RuleKey, WithBump | null> {
  return start === "average" ? data.bump.average : data.bump.shapes[start];
}

/** Both bills under the five sets of rules, without a bump. */
export function heroChart(data: CompareData, start: Start): BarSpec {
  const bills = billsFor(data, start);
  return { kind: "bars", unit: "bill", groups: RULES.map((rule) => pair(rule.label, bills[rule.key])) };
}

/** Both bills under the five sets of rules with one bump; a line across each bar marks the bill without it. */
export function bumpChart(data: CompareData, start: Start): BarSpec {
  const bills = bumpFor(data, start);
  return {
    kind: "bars",
    unit: "bill with the bump",
    markLabel: "without the bump",
    groups: RULES.map((rule) => {
      const entry = bills[rule.key];
      return entry === null ? pair(rule.label, null) : pair(rule.label, entry.with, entry.without);
    }),
  };
}

/** A relative change as the page prints it. A change below a twentieth of a percent counts as none. */
export function percent(share: number): string {
  return (Math.abs(share) * 100).toFixed(1);
}

function changed(share: number): boolean {
  return Math.abs(share) >= 0.0005;
}

/** What a player pays next to playing as a rival: "3.1 percent less than as a rival", "3.1 percent more than as a rival" or "the same as it does as a rival". */
export function comparison(share: number): string {
  if (!changed(share)) return "the same as it does as a rival";
  return `${percent(share)} percent ${share < 0 ? "less" : "more"} than as a rival`;
}

function relative(to: number, from: number): number {
  return (to - from) / from;
}

/** The main comparison under the first chart: Blue's rule against playing as rivals, for both players. */
export function heroSentence(data: CompareData, start: Start): string {
  const bills = billsFor(data, start);
  const rivals = bills.rivals!;
  const committed = bills.committed!;
  const blue = comparison(relative(committed[0], rivals[0]));
  const orange = comparison(relative(committed[1], rivals[1]));
  if (start === "average") return `By committing to a rule, Blue pays ${blue}, on average, and Orange pays ${orange}.`;
  return `From ${startLabel(start)}, by committing to a rule Blue pays ${blue}, and Orange pays ${orange}.`;
}

/** What "No one steers" means for the chosen start, in one sentence. */
export function unsteeredSentence(data: CompareData, start: Start): string {
  if (billsFor(data, start).none === null) return "When no one steers, the rod runs away, so there is no bill to show.";
  return "This shape dies away by itself, so there is a bill even when no one steers.";
}

/** What the bump does to each bill under the plan and under Blue's rule. A bump can also lower a bill, so both ends are given. */
export function bumpSentence(data: CompareData, start: Start): string {
  const bills = bumpFor(data, start);
  const move = (rule: RuleKey, player: 0 | 1) => `from ${formatNumber(bills[rule]!.without[player])} to ${formatNumber(bills[rule]!.with[player])}`;
  const where = start === "average" ? "On average" : `From ${startLabel(start)}`;
  return (
    `${where}, the bump takes Orange's bill ${move("plan", 1)} under the plan and ${move("committed", 1)} under Blue's rule. ` +
    `It takes Blue's bill ${move("plan", 0)} under the plan and ${move("committed", 0)} under its rule.`
  );
}

// ---------------------------------------------------------------- what Blue expects
const SAMPLES = 121;

/** A rule as a curve along the rod: the sum of its coefficients times the wave shapes. */
export function kernelCurve(coefficients: number[], samples = SAMPLES): [number, number][] {
  const points: [number, number][] = [];
  for (let index = 0; index < samples; index++) {
    const place = index / (samples - 1);
    let value = 0;
    for (let k = 0; k < coefficients.length; k++) value += coefficients[k] * (k === 0 ? 1 : Math.SQRT2 * Math.cos(k * Math.PI * place));
    points.push([place, value]);
  }
  return points;
}

export const EXPECTATIONS: { key: Expectation; label: string; rule: string }[] = [
  { key: "smooth", label: "Blue expects smooth starts", rule: "Rule for smooth starts" },
  { key: "rough", label: "Blue expects rough starts", rule: "Rule for rough starts" },
];

/** Blue's two rules as curves along the rod. The chosen one is the solid line. */
export function rulesChart(data: CompareData, chosen: Expectation): LineSpec {
  const series: Series[] = EXPECTATIONS.map((entry) => ({
    label: entry.rule,
    who: "blue",
    dash: entry.key !== chosen,
    curve: true,
    points: kernelCurve(data.expects.rules[entry.key].k1),
  }));
  return {
    kind: "lines",
    x: { label: "place along the rod", log: false, range: [0, 1] },
    y: { label: "how strongly Blue reacts", log: false },
    series,
    bands: [{ from: data.leader_interval[0], to: data.leader_interval[1], who: "blue" }],
  };
}

/** How the chosen rule does on each kind of start, next to playing as rivals. */
export function expectsChart(data: CompareData, chosen: Expectation): BarSpec {
  const average = data.expects.average;
  const groups: BarGroup[] = [];
  for (const starts of ["smooth", "rough"] as Expectation[]) {
    groups.push(pair(`On ${starts} starts, under this rule`, average[chosen][starts]));
    groups.push(pair(`On ${starts} starts, as rivals`, average.rivals[starts]));
  }
  return { kind: "bars", unit: "average bill", groups };
}

/** The chosen rule against playing as rivals, on the starts it was made for and on the other kind. */
export function expectsSentence(data: CompareData, chosen: Expectation): string {
  const other: Expectation = chosen === "smooth" ? "rough" : "smooth";
  const average = data.expects.average;
  const part = (starts: Expectation) => {
    const blue = comparison(relative(average[chosen][starts][0], average.rivals[starts][0]));
    const orange = comparison(relative(average[chosen][starts][1], average.rivals[starts][1]));
    return `Blue pays ${blue} and Orange pays ${orange}`;
  };
  return `With the rule made for ${chosen} starts, on ${chosen} starts ${part(chosen)}. On ${other} starts, ${part(other)}.`;
}

/** Both rules and the rivals on a third kind of start, for which neither rule was made. */
export function flatSentence(data: CompareData): string {
  const average = data.expects.flat.average;
  const bills = (key: Expectation | "rivals") => `${formatNumber(average[key][0])} for Blue and ${formatNumber(average[key][1])} for Orange`;
  return (
    `On starts that are rougher still, with all ${data.modes} wave shapes equally strong, the average bills are ${bills("smooth")} under the rule made for smooth starts, ` +
    `${bills("rough")} under the rule made for rough starts, and ${bills("rivals")} as rivals.`
  );
}

/** How much larger the strongest reaction of one rule is than that of the other. */
export function reactionRatio(data: CompareData): number {
  const peak = (key: Expectation) => Math.max(...kernelCurve(data.expects.rules[key].k1).map((point) => Math.abs(point[1])));
  return peak("smooth") / peak("rough");
}

/**
 * The facts that the fixed sentences of the Compare page state. Each must be
 * true for the text to be true.
 */
export function compareFacts(data: CompareData): Record<string, boolean> {
  const average = data.expects.average;
  const starts: Start[] = ["average", ...SHAPES.map((shape) => shape.key)];
  const rise = (start: Start, rule: RuleKey, player: 0 | 1) => {
    const entry = bumpFor(data, start)[rule]!;
    return relative(entry.with[player], entry.without[player]);
  };
  return {
    "the rule made for smooth starts is the better one for Blue on smooth starts": average.smooth.smooth[0] < average.rough.smooth[0],
    "the rule made for rough starts is the better one for Blue on rough starts": average.rough.rough[0] < average.smooth.rough[0],
    "on the starts it was made for, each rule costs Blue less than playing as a rival": average.smooth.smooth[0] < average.rivals.smooth[0] && average.rough.rough[0] < average.rivals.rough[0],
    "on the starts it was made for, each rule costs Orange more than playing as a rival": average.smooth.smooth[1] > average.rivals.smooth[1] && average.rough.rough[1] > average.rivals.rough[1],
    "the rule made for smooth starts costs Blue more than playing as a rival on rough starts": average.smooth.rough[0] > average.rivals.rough[0],
    "the rule made for smooth starts reacts more strongly than the one made for rough starts": reactionRatio(data) > 1,
    "on starts with all wave shapes equally strong the rule made for smooth starts costs Blue more than the rule made for rough starts": data.expects.flat.average.smooth[0] > data.expects.flat.average.rough[0],
    "the rule for rough starts is the one of the first chart": data.expects.average.rough.rough.every((value, player) => Math.abs(value - data.bills.average.committed![player]) < 1e-9 * value),
    "there is no average bill when no one steers": data.bills.average.none === null,
    "after the bump there is no bill when no one steers, from any start": starts.every((start) => bumpFor(data, start).none === null),
    "on average the bump raises both bills under every set of rules that steers": (["team", "rivals", "plan", "committed"] as RuleKey[]).every((rule) => rise("average", rule, 0) > 0 && rise("average", rule, 1) > 0),
    "from every start the bump raises Orange's bill by a larger share under the plan than under Blue's rule": starts.every((start) => rise(start, "plan", 1) > rise(start, "committed", 1)),
    "on average the bump raises Blue's bill by a larger share under the plan than under its rule": rise("average", "plan", 0) > rise("average", "committed", 0),
    "only a start that dies away by itself has a bill when no one steers": SHAPES.every((shape) => (data.bills.shapes[shape.key].none !== null) === (shape.key === "ripple")),
    "if both followed schedules the rod would run away after the bump": !data.bump.schedules.bounded_after_bump && data.bump.schedules.bump_on_growing_modes > 0,
  };
}

/** Every number of the page as rows: one per start and set of rules. */
export function allNumbers(data: CompareData): { head: string[]; rows: string[][] } {
  const rows: string[][] = [];
  const cell = (value: number | undefined) => (value === undefined ? RUNS_AWAY : value.toPrecision(5));
  for (const start of ["average", ...SHAPES.map((shape) => shape.key)] as Start[]) {
    for (const rule of RULES) {
      const bills = billsFor(data, start)[rule.key];
      const bumped = bumpFor(data, start)[rule.key];
      rows.push([startLabel(start), rule.label, cell(bills?.[0]), cell(bills?.[1]), cell(bumped?.with[0]), cell(bumped?.with[1])]);
    }
  }
  return { head: ["Start", "Rules", "Blue", "Orange", "Blue, with the bump", "Orange, with the bump"], rows };
}
