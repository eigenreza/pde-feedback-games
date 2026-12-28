// What a chart is made of, and the arithmetic behind every chart of the
// site: scales, tick marks, the printed form of a number, and the text and
// the table that go with each chart. Nothing here touches the page.

/** Whose number a mark shows: Blue's, Orange's, or one that belongs to neither player. */
export type Who = "blue" | "orange" | "plain";

export interface Bar {
  who: Who;
  /** Null where there is no number to show; `note` then says why. */
  value: number | null;
  /** Name of a bar that belongs to neither player. */
  label?: string;
  note?: string;
  /** A second level drawn as a line across the bar. The chart's `markLabel` names it. */
  mark?: number;
}

export interface BarGroup {
  label: string;
  bars: Bar[];
}

export interface BarSpec {
  kind: "bars";
  /** What the bars measure, for the text and the table. */
  unit: string;
  groups: BarGroup[];
  /** A level drawn across the whole chart. */
  reference?: { value: number; label: string };
  markLabel?: string;
  /** Decimals of the printed numbers, where the usual form would hide a difference that matters. */
  decimals?: number;
}

export interface Series {
  label: string;
  who: Who;
  dash: boolean;
  points: [number, number][];
  /** A reference line: drawn thin, without markers, and left out of the text and the table. */
  guide?: boolean;
  /** A curve with many points: drawn without a marker at each point. */
  curve?: boolean;
}

export interface Axis {
  label: string;
  log: boolean;
  /** A fixed range. Without it the axis covers the points. */
  range?: [number, number];
  /** Decimals of the numbers printed in the text and the table. */
  decimals?: number;
}

export interface LineSpec {
  kind: "lines";
  x: Axis;
  y: Axis;
  series: Series[];
  /** The vertical axis starts at zero. */
  zero?: boolean;
  /** The points with this horizontal value are ringed. */
  highlight?: number;
  /** Stretches of the horizontal axis that belong to a player. */
  bands?: { from: number; to: number; who: Who }[];
}

export type ChartSpec = BarSpec | LineSpec;

const SUPERSCRIPTS: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/**
 * A number as the charts print it: whole numbers as they are, two decimals
 * from one up, one decimal from a hundred up, three leading digits below
 * one, and a power of ten below a thousandth.
 */
export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return "";
  const size = Math.abs(value);
  if (size === 0) return "0";
  if (Number.isInteger(value) && size < 1e6) return String(value);
  if (size >= 1000) return value.toFixed(0);
  if (size >= 100) return value.toFixed(1);
  if (size >= 1) return value.toFixed(2);
  if (size >= 0.001) return value.toPrecision(3);
  const exponent = Math.floor(Math.log10(size));
  const mantissa = (value / 10 ** exponent).toFixed(1);
  return `${mantissa} × 10${powerOfTen(exponent)}`;
}

/** A number with a fixed count of decimals when one is given, and in the usual form otherwise. */
export function shown(value: number, decimals?: number): string {
  return decimals === undefined ? formatNumber(value) : value.toFixed(decimals);
}

function powerOfTen(exponent: number): string {
  return Array.from(String(exponent), (character) => SUPERSCRIPTS[character]).join("");
}

/** A tick label: the number without zeros at its end, so 0.5 and not 0.500. */
export function formatTick(value: number): string {
  const size = Math.abs(value);
  if (size !== 0 && (size < 0.001 || size >= 1e6)) return formatNumber(value);
  return String(Number(value.toPrecision(6)));
}

/** The labels of the ticks of one axis, all with the same count of decimals. */
export function tickLabels(ticks: number[]): string[] {
  const plain = ticks.map((tick) => Number(tick.toPrecision(6)));
  if (plain.some((tick) => tick !== 0 && (Math.abs(tick) < 0.001 || Math.abs(tick) >= 1e6))) return ticks.map(formatTick);
  const decimals = Math.max(...plain.map((tick) => (String(tick).split(".")[1] ?? "").length));
  return plain.map((tick) => tick.toFixed(decimals));
}

/** A power of ten as a tick label, such as 10⁻⁴. */
export function formatPower(exponent: number): string {
  if (exponent === 0) return "1";
  if (exponent === 1) return "10";
  return `10${powerOfTen(exponent)}`;
}

/** Round tick positions that cover the range from `low` to `high`, about `count` of them. */
export function niceTicks(low: number, high: number, count = 5): number[] {
  if (!(high > low)) return [low];
  const raw = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  // The small allowance keeps a step such as 0.02 when rounding puts the wanted step a hair above it.
  const step = [1, 2, 5, 10].map((factor) => factor * power).find((size) => size >= raw * (1 - 1e-9)) ?? 10 * power;
  const first = Math.ceil(low / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let tick = first; tick <= high + 1e-9 * step; tick += step) ticks.push(Math.abs(tick) < 1e-12 * step ? 0 : Number(tick.toPrecision(12)));
  return ticks;
}

/** The whole decades that hold a range, as the exponents of its two ends. */
export function logDecades(low: number, high: number): [number, number] {
  const first = Math.floor(Math.log10(low) + 1e-9);
  const last = Math.max(first + 1, Math.ceil(Math.log10(high) - 1e-9));
  // Adding zero turns a negative zero into a plain one.
  return [first + 0, last + 0];
}

/** Exponents of the labeled powers of ten inside the decades of a range: evenly spaced, about `count` of them. */
export function logTicks(low: number, high: number, count = 6): number[] {
  const [first, last] = logDecades(low, high);
  const step = Math.max(1, Math.ceil((last - first) / count));
  const ticks: number[] = [];
  for (let exponent = Math.ceil(first / step) * step; exponent <= last; exponent += step) ticks.push(exponent === 0 ? 0 : exponent);
  return ticks;
}

/** A map from the values of an axis to positions on the page, straight or logarithmic. */
export function scale(log: boolean, from: [number, number], to: [number, number]): (value: number) => number {
  const position = (value: number) => (log ? Math.log10(value) : value);
  const a = position(from[0]);
  const b = position(from[1]);
  const slope = b === a ? 0 : (to[1] - to[0]) / (b - a);
  return (value) => to[0] + (position(value) - a) * slope;
}

/** The name that goes with a bar: the player, or the bar's own label. */
export function barName(bar: Bar): string {
  if (bar.who === "blue") return "Blue";
  if (bar.who === "orange") return "Orange";
  return bar.label ?? "";
}

function barText(bar: Bar, spec: BarSpec): string {
  const name = barName(bar);
  if (bar.value === null) return `${name} ${bar.note ?? "no number"}`;
  const marked = bar.mark !== undefined && spec.markLabel ? ` (${shown(bar.mark, spec.decimals)} ${spec.markLabel})` : "";
  return `${name} ${shown(bar.value, spec.decimals)}${marked}`;
}

/** Every number of a bar chart in one paragraph, group by group. */
export function barSummary(spec: BarSpec): string {
  const groups = spec.groups.map((group) => {
    const notes = new Set(group.bars.map((bar) => (bar.value === null ? (bar.note ?? "no number") : null)));
    // A group without any number is described once, not once per bar.
    if (notes.size === 1 && !notes.has(null)) return `${group.label}: ${[...notes][0]}.`;
    return `${group.label}: ${group.bars.map((bar) => barText(bar, spec)).join(", ")}.`;
  });
  const reference = spec.reference ? ` The line marks ${spec.reference.label}.` : "";
  return `${capitalize(spec.unit)}. ${groups.join(" ")}${reference}`;
}

/** The measured lines of a chart in one paragraph: every point of a short line, the two ends of a long one. */
export function lineSummary(spec: LineSpec): string {
  const lines = spec.series
    .filter((series) => !series.guide && series.points.length > 0)
    .map((series) => {
      const at = (point: [number, number]) => `${shown(point[1], spec.y.decimals)} at ${shown(point[0], spec.x.decimals)}`;
      if (series.points.length <= 4) return `${capitalize(series.label)}: ${series.points.map(at).join(", ")}.`;
      const first = series.points[0];
      const last = series.points[series.points.length - 1];
      return `${capitalize(series.label)}: from ${at(first)} to ${at(last)}.`;
    });
  return `${capitalize(spec.y.label)} against ${spec.x.label}. ${lines.join(" ")}`;
}

export function summaryOf(spec: ChartSpec): string {
  return spec.kind === "bars" ? barSummary(spec) : lineSummary(spec);
}

export interface Table {
  head: string[];
  rows: string[][];
}

/** All numbers of a chart as a table: one row per group of bars, or per horizontal value of a line chart. */
export function tableOf(spec: ChartSpec): Table {
  if (spec.kind === "bars") {
    const names: string[] = [];
    for (const group of spec.groups) for (const bar of group.bars) if (!names.includes(barName(bar))) names.push(barName(bar));
    const columns = spec.markLabel ? names.flatMap((name) => [name, `${name}, ${spec.markLabel}`]) : names;
    const rows = spec.groups.map((group) => {
      const cells = names.flatMap((name) => {
        const bar = group.bars.find((entry) => barName(entry) === name);
        const value = bar === undefined ? "" : bar.value === null ? (bar.note ?? "") : shown(bar.value, spec.decimals);
        if (!spec.markLabel) return [value];
        return [value, bar?.mark === undefined ? "" : shown(bar.mark, spec.decimals)];
      });
      return [group.label, ...cells];
    });
    return { head: [capitalize(spec.unit), ...columns], rows };
  }
  const measured = spec.series.filter((series) => !series.guide);
  const every = [...new Set(measured.flatMap((series) => series.points.map((point) => point[0])))].sort((a, b) => a - b);
  // A curve is sampled far more finely than a reader of the table needs.
  const positions = measured.every((series) => series.curve) ? thinned(every, CURVE_ROWS) : every;
  const rows = positions.map((x) => [
    shown(x, spec.x.decimals),
    ...measured.map((series) => {
      const point = series.points.find((entry) => entry[0] === x);
      return point ? shown(point[1], spec.y.decimals) : "";
    }),
  ]);
  return { head: [capitalize(spec.x.label), ...measured.map((series) => capitalize(series.label))], rows };
}

/** The largest number of rows in the table of a curve. */
export const CURVE_ROWS = 25;

/** At most `limit` of the entries, evenly spaced by index, with the first and the last among them. */
export function thinned<T>(entries: T[], limit: number): T[] {
  if (entries.length <= limit) return entries;
  const stride = Math.ceil((entries.length - 1) / (limit - 1));
  const kept = entries.filter((_, index) => index % stride === 0);
  const last = entries[entries.length - 1];
  if (kept[kept.length - 1] !== last) kept.push(last);
  return kept;
}

export function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Splits a label into lines of at most `width` characters, breaking between words. */
export function wrap(text: string, width: number): string[] {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(" ")) {
    if (line !== "" && line.length + 1 + word.length > width) {
      lines.push(line);
      line = word;
    } else {
      line = line === "" ? word : `${line} ${word}`;
    }
  }
  if (line !== "") lines.push(line);
  return lines;
}

/** Smallest and largest of the values, or null when there are none. */
export function extent(values: number[]): [number, number] | null {
  const finite = values.filter((value) => Number.isFinite(value));
  if (finite.length === 0) return null;
  return [Math.min(...finite), Math.max(...finite)];
}
