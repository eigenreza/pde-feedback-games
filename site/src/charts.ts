// Drawing of the charts: bars and lines as plain SVG, at the width of the
// place they sit in. Blue's marks are squares and Orange's are circles, so
// that no reading depends on color. Each chart comes with its numbers as
// text and as a table.

import { Bar, BarSpec, barName, ChartSpec, extent, formatPower, LineSpec, logDecades, logTicks, niceTicks, scale, Series, shown, summaryOf, tableOf, tickLabels, Who, wrap } from "./chart-math";

const SVG = "http://www.w3.org/2000/svg";
/** Width of one character of the chart's text, as a share of the font size. Used to break labels into lines. */
const CHARACTER = 0.56;
const FONT = 14;

function svg<K extends keyof SVGElementTagNameMap>(name: K, attributes: Record<string, string | number> = {}, className?: string): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (className) node.setAttribute("class", className);
  return node;
}

function text(content: string, x: number, y: number, className = "", anchor: "start" | "middle" | "end" = "start"): SVGTextElement {
  const node = svg("text", { x, y, "text-anchor": anchor }, `chart-text ${className}`.trim());
  node.textContent = content;
  return node;
}

/** The mark of a player or of a plain series: a square for Blue, a circle for Orange, other shapes for the rest. */
function marker(who: Who, x: number, y: number, size: number, shape = 0): SVGElement {
  const half = size / 2;
  if (who === "blue") return svg("rect", { x: x - half, y: y - half, width: size, height: size }, "mark blue");
  if (who === "orange") return svg("circle", { cx: x, cy: y, r: half }, "mark orange");
  if (shape % 2 === 0) return svg("path", { d: `M${x} ${y - half - 1}L${x + half + 1} ${y}L${x} ${y + half + 1}L${x - half - 1} ${y}Z` }, "mark plain");
  return svg("path", { d: `M${x} ${y - half - 1}L${x + half + 1} ${y + half}L${x - half - 1} ${y + half}Z` }, "mark plain");
}

// ---------------------------------------------------------------- bars
const BAR = 18;
const BAR_STEP = 26;
const LINE = 19;

function drawBars(spec: BarSpec, width: number): SVGSVGElement {
  const names = spec.groups.flatMap((group) => group.bars.map(barName));
  const nameWidth = Math.ceil(Math.max(...names.map((name) => name.length)) * FONT * CHARACTER) + 8;
  const left = 20 + nameWidth;
  // Room at the right for the number printed after the longest bar.
  const right = 84;
  const values = spec.groups.flatMap((group) => group.bars.flatMap((bar) => [bar.value ?? 0, bar.mark ?? 0]));
  const top = Math.max(...values, spec.reference?.value ?? 0);
  const x = scale(false, [0, top > 0 ? top : 1], [left, Math.max(left + 40, width - right)]);
  const perLine = Math.max(12, Math.floor(width / (FONT * CHARACTER)));

  const root = svg("svg", { width, role: "img" }, "chart");
  let y = spec.reference ? LINE + 4 : 4;
  const first = y;
  for (const group of spec.groups) {
    for (const line of wrap(group.label, perLine)) {
      y += LINE;
      root.append(text(line, 0, y - 4, "group"));
    }
    y += 4;
    for (const bar of group.bars) {
      const middle = y + BAR / 2;
      root.append(marker(bar.who, 7, middle, 12), text(barName(bar), 20, middle + 5));
      if (bar.value === null) {
        root.append(text(bar.note ?? "", left, middle + 5, "note"));
      } else {
        const end = x(bar.value);
        root.append(svg("rect", { x: left, y, width: Math.max(1, end - left), height: BAR, rx: 2 }, `bar ${bar.who}`));
        let labelAt = end;
        if (bar.mark !== undefined) {
          const at = x(bar.mark);
          root.append(svg("line", { x1: at, x2: at, y1: y - 3, y2: y + BAR + 3 }, "bar-mark-halo"), svg("line", { x1: at, x2: at, y1: y - 3, y2: y + BAR + 3 }, "bar-mark"));
          labelAt = Math.max(end, at);
        }
        root.append(text(shown(bar.value, spec.decimals), labelAt + 7, middle + 5, "value"));
      }
      y += BAR_STEP;
    }
    y += 8;
  }
  if (spec.reference) {
    const at = x(spec.reference.value);
    root.append(svg("line", { x1: at, x2: at, y1: first, y2: y - 6 }, "reference"), text(spec.reference.label, at, first - 4, "axis", "middle"));
  }
  root.setAttribute("height", String(y));
  root.setAttribute("viewBox", `0 0 ${width} ${y}`);
  return root;
}

// ---------------------------------------------------------------- lines
function axisRange(spec: LineSpec, axis: 0 | 1): [number, number] {
  const settings = axis === 0 ? spec.x : spec.y;
  if (settings.range) return settings.range;
  const found = extent(spec.series.flatMap((series) => series.points.map((point) => point[axis]))) ?? [0, 1];
  let [low, high] = found;
  if (settings.log) return [low, high];
  if (axis === 1) {
    if (spec.zero) low = Math.min(low, 0);
    const pad = (high - low || Math.abs(high) || 1) * 0.08;
    return [spec.zero && low === 0 ? 0 : low - pad, high + pad];
  }
  return [low, high];
}

/** Positions along a curve where a player's mark is put, so that the curve is not told by its color alone. */
function markPositions(count: number): number[] {
  const marks = 5;
  if (count <= marks + 2) return Array.from({ length: count }, (_, index) => index);
  return Array.from({ length: marks }, (_, index) => Math.round(((index + 1) * (count - 1)) / (marks + 1)));
}

function drawLines(spec: LineSpec, width: number): SVGSVGElement {
  const height = Math.round(Math.min(340, Math.max(230, width * 0.56)));
  const margin = { left: 62, right: 18, top: 30, bottom: 48 };
  const xRange = axisRange(spec, 0);
  const yRange = axisRange(spec, 1);
  const xTicks = spec.x.log ? logTicks(xRange[0], xRange[1]) : niceTicks(xRange[0], xRange[1], width < 480 ? 4 : 6);
  const yTicks = spec.y.log ? logTicks(yRange[0], yRange[1], 5) : niceTicks(yRange[0], yRange[1], 5);
  // A logarithmic axis runs over whole decades.
  const span = (range: [number, number], log: boolean): [number, number] => {
    if (!log) return range;
    const [first, last] = logDecades(range[0], range[1]);
    return [10 ** first, 10 ** last];
  };
  const xFull = span(xRange, spec.x.log);
  const yFull = span(yRange, spec.y.log);
  const x = scale(spec.x.log, xFull, [margin.left, width - margin.right]);
  const y = scale(spec.y.log, yFull, [height - margin.bottom, margin.top]);
  const value = (tick: number, log: boolean) => (log ? 10 ** tick : tick);
  const labels = (ticks: number[], log: boolean) => (log ? ticks.map(formatPower) : tickLabels(ticks));

  const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img" }, "chart");
  const yLabels = labels(yTicks, spec.y.log);
  yTicks.forEach((tick, index) => {
    const at = y(value(tick, spec.y.log));
    root.append(svg("line", { x1: margin.left, x2: width - margin.right, y1: at, y2: at }, tick === 0 && !spec.y.log ? "grid zero" : "grid"));
    root.append(text(yLabels[index], margin.left - 8, at + 5, "axis", "end"));
  });
  // The measured positions themselves are the ticks when there are few of them.
  const positions = [...new Set(spec.series.filter((series) => !series.guide && !series.curve).flatMap((series) => series.points.map((point) => point[0])))];
  const few = positions.length > 0 && positions.length <= 9 && !spec.x.range;
  const shownTicks = few ? [...positions].sort((a, b) => a - b) : xTicks;
  const names = few ? tickLabels(shownTicks) : labels(xTicks, spec.x.log);
  const xLabels = shownTicks.map((tick, index) => ({ at: x(few ? tick : value(tick, spec.x.log)), label: names[index] }));
  let lastEnd = -Infinity;
  for (const tick of xLabels.sort((a, b) => a.at - b.at)) {
    root.append(svg("line", { x1: tick.at, x2: tick.at, y1: height - margin.bottom, y2: height - margin.bottom + 5 }, "tick"));
    const half = (tick.label.length * FONT * CHARACTER) / 2;
    // A label that would run into the one before it is left out.
    if (tick.at - half < lastEnd + 6) continue;
    root.append(text(tick.label, tick.at, height - margin.bottom + 20, "axis", "middle"));
    lastEnd = tick.at + half;
  }
  root.append(svg("line", { x1: margin.left, x2: width - margin.right, y1: height - margin.bottom, y2: height - margin.bottom }, "axis-line"));
  root.append(text(spec.x.label, (margin.left + width - margin.right) / 2, height - 6, "axis", "middle"));
  // The name of the vertical axis is written level, above the plot, so that it reads without turning the head.
  root.append(text(spec.y.label, 0, 14, "axis"));

  for (const band of spec.bands ?? []) {
    const from = x(band.from);
    const to = x(band.to);
    const base = height - margin.bottom;
    root.append(svg("rect", { x: from, y: base - 5, width: to - from, height: 5 }, `bar ${band.who}`), marker(band.who, (from + to) / 2, base - 13, 10));
  }

  let plain = 0;
  for (const series of spec.series) {
    if (series.points.length === 0) continue;
    const path = series.points.map((point, index) => `${index === 0 ? "M" : "L"}${x(point[0]).toFixed(1)} ${y(point[1]).toFixed(1)}`).join("");
    const kind = series.guide ? "guide" : series.who;
    root.append(svg("path", { d: path }, `line ${kind}${series.dash ? " dash" : ""}`));
    if (series.guide) continue;
    const shape = series.who === "plain" ? plain++ : 0;
    const indices = series.curve ? markPositions(series.points.length) : series.points.map((_, index) => index);
    for (const index of indices) {
      const point = series.points[index];
      root.append(marker(series.who, x(point[0]), y(point[1]), 9, shape));
    }
    if (spec.highlight !== undefined) {
      const point = series.points.find((entry) => entry[0] === spec.highlight);
      if (point) root.append(svg("circle", { cx: x(point[0]), cy: y(point[1]), r: 10 }, "ring"));
    }
  }
  return root;
}

/** A sample of a series for the legend: a piece of its line with its mark. */
function swatch(series: Series, shape: number): SVGSVGElement {
  const root = svg("svg", { width: 34, height: 14, viewBox: "0 0 34 14", "aria-hidden": "true", focusable: "false" }, "swatch");
  root.append(svg("path", { d: "M1 7L33 7" }, `line ${series.guide ? "guide" : series.who}${series.dash ? " dash" : ""}`));
  if (!series.guide) root.append(marker(series.who, 17, 7, 9, shape));
  return root;
}

function legend(spec: LineSpec): HTMLUListElement {
  const list = document.createElement("ul");
  list.className = "legend";
  let plain = 0;
  for (const series of spec.series) {
    const item = document.createElement("li");
    const shape = series.who === "plain" && !series.guide ? plain++ : 0;
    item.append(swatch(series, shape), series.label);
    list.append(item);
  }
  return list;
}

// ---------------------------------------------------------------- a chart with its text
let counter = 0;

function table(spec: ChartSpec, caption: string): HTMLElement {
  const content = tableOf(spec);
  const holder = document.createElement("div");
  holder.className = "numbers";
  // A wide table scrolls sideways on a narrow screen, so the keyboard must be able to reach it.
  holder.tabIndex = 0;
  holder.setAttribute("role", "group");
  holder.setAttribute("aria-label", `Table: ${caption}`);
  const node = document.createElement("table");
  const head = node.createTHead().insertRow();
  content.head.forEach((cell) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = cell;
    head.append(th);
  });
  const body = node.createTBody();
  for (const row of content.rows) {
    const tr = body.insertRow();
    row.forEach((cell, index) => {
      const td = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) (td as HTMLTableCellElement).scope = "row";
      td.textContent = cell;
      tr.append(td);
    });
  }
  holder.append(node);
  return holder;
}

export interface Chart {
  /** Replaces what the chart shows. */
  update(spec: ChartSpec): void;
  /** Redraws the picture only, for the frames of a moving chart. The text and the table keep the last full update. */
  frame(spec: ChartSpec): void;
}

export interface ChartOptions {
  /** A short name of the chart, read out in place of the picture. */
  name: string;
  /** Elements put at the top of the expander, above the chart's text. */
  extra?: () => Node[];
  /** Name of the expander. */
  expander?: string;
}

/**
 * Puts a chart into `holder`: the picture, a legend for a chart of lines,
 * and an expander with the chart's numbers as one paragraph and as a table.
 * The picture is drawn again when the width of the holder changes.
 */
export function mountChart(holder: HTMLElement, initial: ChartSpec, options: ChartOptions): Chart {
  const id = `chart-${++counter}`;
  holder.classList.add("chart-holder");
  const picture = document.createElement("div");
  picture.className = "chart-picture";
  const legendSlot = document.createElement("div");
  const details = document.createElement("details");
  details.className = "chart-details";
  const summary = document.createElement("summary");
  summary.textContent = options.expander ?? "The chart as text";
  const hidden = document.createElement("span");
  hidden.className = "visually-hidden";
  hidden.textContent = `: ${options.name}`;
  summary.append(hidden);
  const words = document.createElement("p");
  words.id = `${id}-text`;
  words.className = "chart-words";
  const tableSlot = document.createElement("div");
  details.append(summary, ...(options.extra?.() ?? []), words, tableSlot);
  holder.replaceChildren(picture, legendSlot, details);

  let spec = initial;
  let drawnWidth = 0;
  const draw = () => {
    picture.classList.toggle("bars", spec.kind === "bars");
    const width = Math.max(260, Math.floor(picture.clientWidth));
    drawnWidth = width;
    const root = spec.kind === "bars" ? drawBars(spec, width) : drawLines(spec, width);
    root.setAttribute("aria-label", options.name);
    root.setAttribute("aria-describedby", words.id);
    picture.replaceChildren(root);
  };
  const describe = () => {
    words.textContent = summaryOf(spec);
    tableSlot.replaceChildren(table(spec, options.name));
    legendSlot.replaceChildren(...(spec.kind === "lines" && spec.series.length > 1 ? [legend(spec)] : []));
  };
  draw();
  describe();
  new ResizeObserver(() => {
    if (Math.max(260, Math.floor(picture.clientWidth)) !== drawnWidth) draw();
  }).observe(picture);
  return {
    update(next) {
      spec = next;
      draw();
      describe();
    },
    frame(next) {
      spec = next;
      draw();
    },
  };
}

/** The marker of a player followed by its name, for tables and sentences. */
export function playerName(who: "blue" | "orange"): HTMLSpanElement {
  const holder = document.createElement("span");
  holder.className = "player";
  const mark = document.createElement("span");
  mark.className = who === "blue" ? "marker square" : "marker round";
  mark.setAttribute("aria-hidden", "true");
  holder.append(mark, who === "blue" ? "Blue" : "Orange");
  return holder;
}

export type { Bar };
