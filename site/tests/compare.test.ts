// The Compare page against its data file: the fixed sentences, the generated
// ones, and the charts.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { AboutData } from "../src/about-facts";
import { barSummary, formatNumber } from "../src/chart-math";
import {
  allNumbers,
  bumpChart,
  bumpSentence,
  CompareData,
  compareFacts,
  comparison,
  expectsChart,
  expectsSentence,
  flatSentence,
  heroChart,
  heroSentence,
  kernelCurve,
  RULES,
  rulesChart,
  SHAPES,
  unsteeredSentence,
} from "../src/compare-facts";
import { PlayData } from "../src/linear";

function read<T>(name: string): T {
  return JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", name), "utf-8")) as T;
}

const data = read<CompareData>("compare.json");
const about = read<AboutData>("about.json");
const play = read<PlayData>("play-linear.json");

describe("the story told by the fixed sentences of Compare", () => {
  for (const [fact, holds] of Object.entries(compareFacts(data))) {
    it(fact, () => expect(holds).toBe(true));
  }
});

describe("the numbers of Compare", () => {
  it("agree with the numbers behind the About page", () => {
    for (const rule of ["team", "rivals", "committed"] as const) {
      expect(data.bills.average[rule]![0]).toBeCloseTo(about.average_bills[rule][0], 9);
      expect(data.bills.average[rule]![1]).toBeCloseTo(about.average_bills[rule][1], 9);
    }
    for (const rule of ["team", "rivals", "plan", "committed"] as const) {
      for (const shape of SHAPES) {
        const here = data.bills.shapes[shape.key][rule]!;
        const there = about.preset_bills[rule][shape.key]!;
        expect(Math.abs(here[0] - there[0])).toBeLessThan(1e-8 * there[0]);
        expect(Math.abs(here[1] - there[1])).toBeLessThan(1e-8 * there[1]);
      }
    }
  });

  it("use the rule of the Play page as the rule for rough starts", () => {
    const committed = (play.rules as unknown as Record<string, { k1: number[] }>).committed.k1;
    data.expects.rules.rough.k1.forEach((value, index) => expect(value).toBeCloseTo(committed[index], 12));
    expect(committed.slice(data.leader_modes).every((value) => value === 0)).toBe(true);
    expect(data.default_profile).toBe(play.default_profile);
  });
});

describe("the charts of Compare", () => {
  it("show five groups in the order of the Play page, with a bar for Blue and one for Orange", () => {
    for (const start of ["average", ...SHAPES.map((shape) => shape.key)]) {
      for (const chart of [heroChart(data, start), bumpChart(data, start)]) {
        expect(chart.groups.map((group) => group.label)).toEqual(RULES.map((rule) => rule.label));
        for (const group of chart.groups) expect(group.bars.map((bar) => bar.who)).toEqual(["blue", "orange"]);
      }
    }
  });

  it("say that the rod runs away where there is no bill, and never show a number there", () => {
    const chart = heroChart(data, "average");
    expect(chart.groups[0].bars.every((bar) => bar.value === null && bar.note === "runs away")).toBe(true);
    expect(barSummary(chart)).toContain("No one steers: runs away.");
    for (const start of ["average", ...SHAPES.map((shape) => shape.key)]) {
      expect(barSummary(bumpChart(data, start))).toContain("No one steers: runs away.");
    }
    expect(unsteeredSentence(data, "average")).toContain("runs away");
    expect(unsteeredSentence(data, "ripple")).toContain("dies away by itself");
  });

  it("show the bills of the data file", () => {
    const chart = heroChart(data, "one-hump");
    RULES.forEach((rule, index) => {
      const bills = data.bills.shapes["one-hump"][rule.key];
      expect(chart.groups[index].bars.map((bar) => bar.value)).toEqual(bills === null ? [null, null] : bills);
    });
    const bumped = bumpChart(data, "average");
    expect(bumped.groups[3].bars.map((bar) => bar.value)).toEqual(data.bump.average.plan!.with);
    expect(bumped.groups[3].bars.map((bar) => bar.mark)).toEqual(data.bump.average.plan!.without);
  });

  it("draw each rule as a curve from one end of the rod to the other", () => {
    const flat = kernelCurve([2, 0, 0]);
    expect(flat[0]).toEqual([0, 2]);
    expect(flat[flat.length - 1]).toEqual([1, 2]);
    const wave = kernelCurve([0, 1], 3);
    expect(wave[0][1]).toBeCloseTo(Math.SQRT2, 12);
    expect(wave[1][1]).toBeCloseTo(0, 12);
    expect(wave[2][1]).toBeCloseTo(-Math.SQRT2, 12);
    const chart = rulesChart(data, "smooth");
    expect(chart.series.map((series) => series.dash)).toEqual([false, true]);
    expect(rulesChart(data, "rough").series.map((series) => series.dash)).toEqual([true, false]);
    expect(chart.series.every((series) => series.who === "blue")).toBe(true);
  });

  it("show the chosen rule next to the rivals on both kinds of start", () => {
    const chart = expectsChart(data, "smooth");
    expect(chart.groups.map((group) => group.label)).toEqual([
      "On smooth starts, under this rule",
      "On smooth starts, as rivals",
      "On rough starts, under this rule",
      "On rough starts, as rivals",
    ]);
    expect(chart.groups[2].bars.map((bar) => bar.value)).toEqual(data.expects.average.smooth.rough);
    expect(chart.groups[3].bars.map((bar) => bar.value)).toEqual(data.expects.average.rivals.rough);
  });
});

describe("the generated sentences of Compare", () => {
  it("say what a player pays next to playing as a rival", () => {
    expect(comparison(-0.0057)).toBe("0.6 percent less than as a rival");
    expect(comparison(0.0197)).toBe("2.0 percent more than as a rival");
    expect(comparison(0.0002)).toBe("the same as it does as a rival");
  });

  it("never say what Blue pays without saying what Orange pays", () => {
    for (const start of ["average", ...SHAPES.map((shape) => shape.key)]) {
      for (const sentence of [heroSentence(data, start), bumpSentence(data, start)]) {
        expect(sentence).toContain("Blue");
        expect(sentence).toContain("Orange");
      }
    }
    for (const chosen of ["smooth", "rough"] as const) {
      const sentence = expectsSentence(data, chosen);
      expect(sentence.match(/Blue pays/g)).toHaveLength(2);
      expect(sentence.match(/Orange pays/g)).toHaveLength(2);
    }
  });

  it("give all six bills on the starts for which neither rule was made", () => {
    const sentence = flatSentence(data);
    for (const key of ["smooth", "rough", "rivals"] as const) {
      for (const value of data.expects.flat.average[key]) expect(sentence).toContain(formatNumber(value));
    }
    expect(sentence.match(/for Blue/g)).toHaveLength(3);
    expect(sentence.match(/for Orange/g)).toHaveLength(3);
    expect(data.expects.flat.exponent).toBe(0);
  });

  it("state the average change with the numbers of the data file", () => {
    const { rivals, committed } = data.bills.average;
    const blue = ((100 * (rivals![0] - committed![0])) / rivals![0]).toFixed(1);
    const orange = ((100 * (committed![1] - rivals![1])) / rivals![1]).toFixed(1);
    expect(heroSentence(data, "average")).toBe(
      `By committing to a rule, Blue pays ${blue} percent less than as a rival, on average, and Orange pays ${orange} percent more than as a rival.`,
    );
  });

  it("list every start under every set of rules in the table of all numbers", () => {
    const table = allNumbers(data);
    expect(table.rows).toHaveLength((SHAPES.length + 1) * RULES.length);
    expect(table.rows.every((row) => row.length === table.head.length)).toBe(true);
    expect(table.rows[0]).toEqual(["Average over many shapes", "No one steers", "runs away", "runs away", "runs away", "runs away"]);
  });
});
