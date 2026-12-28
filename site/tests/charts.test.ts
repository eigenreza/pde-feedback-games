// The arithmetic of the charts: printed numbers, ticks, scales, and the text
// and the table that go with a chart.
import { describe, expect, it } from "vitest";
import { barSummary, BarSpec, CURVE_ROWS, formatNumber, formatPower, formatTick, lineSummary, LineSpec, logDecades, logTicks, niceTicks, scale, shown, tableOf, thinned, tickLabels, wrap } from "../src/chart-math";

describe("printed numbers", () => {
  it("keeps whole numbers, and rounds the rest by their size", () => {
    expect(formatNumber(0)).toBe("0");
    expect(formatNumber(8)).toBe("8");
    expect(formatNumber(137.396)).toBe("137.4");
    expect(formatNumber(13.0812)).toBe("13.08");
    expect(formatNumber(1.5)).toBe("1.50");
    expect(formatNumber(0.12708)).toBe("0.127");
    expect(formatNumber(0.0027564)).toBe("0.00276");
    expect(formatNumber(-0.25)).toBe("-0.250");
    expect(formatNumber(1234.5)).toBe("1235");
  });

  it("writes a very small number with a power of ten", () => {
    expect(formatNumber(1.4895e-5)).toBe("1.5 × 10⁻⁵");
    expect(formatNumber(7.93e-9)).toBe("7.9 × 10⁻⁹");
    expect(formatPower(-4)).toBe("10⁻⁴");
    expect(formatPower(0)).toBe("1");
    expect(formatPower(1)).toBe("10");
    expect(formatPower(12)).toBe("10¹²");
  });

  it("has nothing to print for a value that is not a number", () => {
    expect(formatNumber(Number.NaN)).toBe("");
    expect(formatNumber(Number.POSITIVE_INFINITY)).toBe("");
  });

  it("uses a fixed count of decimals where one is asked for", () => {
    expect(shown(13.081247, 4)).toBe("13.0812");
    expect(shown(13.081247)).toBe("13.08");
  });
});

describe("ticks and scales", () => {
  it("covers a range with round steps", () => {
    expect(niceTicks(0, 1)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(0, 137, 5)).toEqual([0, 50, 100]);
    expect(niceTicks(13.08, 13.16, 4)).toEqual([13.08, 13.1, 13.12, 13.14, 13.16]);
    expect(niceTicks(-180, 190, 5)).toEqual([-100, 0, 100]);
    expect(niceTicks(2, 2)).toEqual([2]);
  });

  it("covers a logarithmic range with powers of ten", () => {
    expect(logDecades(0.05, 1)).toEqual([-2, 0]);
    expect(logTicks(0.05, 1)).toEqual([-2, -1, 0]);
    expect(logTicks(1.5e-5, 0.065, 5)).toEqual([-5, -4, -3, -2, -1]);
    // A wide range is labeled at every fourth decade, and the axis still ends at the decades that hold it.
    expect(logDecades(2e-17, 0.104)).toEqual([-17, 0]);
    expect(logTicks(2e-17, 0.104, 5)).toEqual([-16, -12, -8, -4, 0]);
    // A range inside one decade still spans a decade.
    expect(logDecades(2, 3)).toEqual([0, 1]);
  });

  it("labels the ticks of an axis with one count of decimals", () => {
    expect(tickLabels([13.08, 13.1, 13.12])).toEqual(["13.08", "13.10", "13.12"]);
    expect(tickLabels([0, 0.5, 1])).toEqual(["0.0", "0.5", "1.0"]);
    expect(tickLabels([-100, 0, 100])).toEqual(["-100", "0", "100"]);
    expect(tickLabels([2, 4, 8, 16])).toEqual(["2", "4", "8", "16"]);
    expect(formatTick(0.5)).toBe("0.5");
    expect(formatTick(7.7)).toBe("7.7");
    expect(formatTick(3.4e-4)).toBe("3.4 × 10⁻⁴");
  });

  it("maps values to positions, straight and logarithmic", () => {
    const straight = scale(false, [0, 10], [100, 300]);
    expect(straight(0)).toBe(100);
    expect(straight(5)).toBe(200);
    const log = scale(true, [1, 100], [0, 200]);
    expect(log(10)).toBeCloseTo(100, 10);
    // A range of one value puts everything at the start.
    expect(scale(false, [3, 3], [50, 90])(3)).toBe(50);
  });

  it("breaks a label between words", () => {
    expect(wrap("Committed rule, bump near Orange's end", 20)).toEqual(["Committed rule, bump", "near Orange's end"]);
    expect(wrap("Team", 4)).toEqual(["Team"]);
    expect(wrap("a verylongword b", 5)).toEqual(["a", "verylongword", "b"]);
  });
});

const bars: BarSpec = {
  kind: "bars",
  unit: "bill",
  markLabel: "without the bump",
  groups: [
    { label: "No one steers", bars: [{ who: "blue", value: null, note: "runs away" }, { who: "orange", value: null, note: "runs away" }] },
    { label: "Rivals", bars: [{ who: "blue", value: 13.84, mark: 13.16 }, { who: "orange", value: 19.63, mark: 18.7 }] },
  ],
};

const lines: LineSpec = {
  kind: "lines",
  x: { label: "number of modes", log: true },
  y: { label: "ratio", log: false },
  series: [
    { label: "equal effort prices", who: "plain", dash: false, points: [[2, 0.1016], [4, 0.1265], [8, 0.1271], [16, 0.1271], [32, 0.1271]] },
    { label: "expensive first player", who: "plain", dash: true, points: [[2, 0.1043], [4, 0.1301]] },
    { label: "a reference", who: "plain", dash: false, guide: true, points: [[2, 1], [32, 1]] },
  ],
};

describe("a chart as text", () => {
  it("says every number of a bar chart, and says once why a group has none", () => {
    expect(barSummary(bars)).toBe("Bill. No one steers: runs away. Rivals: Blue 13.84 (13.16 without the bump), Orange 19.63 (18.70 without the bump).");
  });

  it("names the level drawn across a bar chart", () => {
    const spec: BarSpec = { kind: "bars", unit: "ratio", groups: [{ label: "First", bars: [{ who: "plain", value: 0.21, label: "ratio" }] }], reference: { value: 1, label: "one" } };
    expect(barSummary(spec)).toBe("Ratio. First: ratio 0.210. The line marks one.");
  });

  it("gives every point of a short line, the two ends of a long one, and leaves reference lines out", () => {
    expect(lineSummary(lines)).toBe(
      "Ratio against number of modes. Equal effort prices: from 0.102 at 2 to 0.127 at 32. Expensive first player: 0.104 at 2, 0.130 at 4.",
    );
  });
});

describe("a chart as a table", () => {
  it("has one row per group of bars, with the level without the bump next to each bar", () => {
    const table = tableOf(bars);
    expect(table.head).toEqual(["Bill", "Blue", "Blue, without the bump", "Orange", "Orange, without the bump"]);
    expect(table.rows).toEqual([
      ["No one steers", "runs away", "", "runs away", ""],
      ["Rivals", "13.84", "13.16", "19.63", "18.70"],
    ]);
  });

  it("has one row per position of a line chart, and an empty cell where a line has no point", () => {
    const table = tableOf(lines);
    expect(table.head).toEqual(["Number of modes", "Equal effort prices", "Expensive first player"]);
    expect(table.rows[0]).toEqual(["2", "0.102", "0.104"]);
    expect(table.rows[2]).toEqual(["8", "0.127", ""]);
    expect(table.rows).toHaveLength(5);
  });

  it("gives a curve a table of few rows, from one end to the other", () => {
    const points = Array.from({ length: 121 }, (_, index): [number, number] => [index / 120, index]);
    const curve: LineSpec = {
      kind: "lines",
      x: { label: "place along the rod", log: false },
      y: { label: "how strongly Blue reacts", log: false },
      series: [{ label: "Blue's rule", who: "blue", dash: false, curve: true, points }],
    };
    const table = tableOf(curve);
    expect(table.rows).toHaveLength(CURVE_ROWS);
    expect(table.rows[0][1]).toBe(shown(0));
    expect(table.rows[CURVE_ROWS - 1][1]).toBe(shown(120));
    expect(thinned([1, 2, 3], 5)).toEqual([1, 2, 3]);
    expect(thinned([0, 1, 2, 3, 4, 5, 6, 7], 4)).toEqual([0, 3, 6, 7]);
  });
});
