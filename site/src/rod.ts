// Drawing of the rod: a strip with the last moments on top, the temperature
// as a curve over a colored bar, and the two actuator zones with their
// pushes underneath.

import { basisAt, midpoints, synthesize } from "./shapes";

export interface RodGeometry {
  width: number;
  height: number;
  left: number;
  right: number;
  stripTop: number;
  stripHeight: number;
  center: number;
  scale: number;
  barHeight: number;
  zoneTop: number;
  arrow: number;
}

export interface Zones {
  leader: [number, number];
  follower: [number, number];
}

const SAMPLES = 240;
/** Rows of the strip of the last moments; one row per recorded profile. */
const STRIP_ROWS = 96;
/** Temperatures beyond this value are drawn at the edge of the picture. */
export const DISPLAY_RANGE = 1.5;

function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Sizes a canvas for sharp drawing at its size on the page and returns that size in CSS pixels. */
function fitCanvas(canvas: HTMLCanvasElement, context: CanvasRenderingContext2D): { width: number; height: number } {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { width, height };
}

/** Diverging purple-to-green scale; it shares no hue with the two players' colors. */
function temperatureColor(value: number, light: boolean): string {
  const t = Math.max(-1, Math.min(1, value / DISPLAY_RANGE));
  const middle = light ? [236, 236, 232] : [46, 50, 58];
  const end = t >= 0 ? (light ? [118, 42, 131] : [194, 133, 214]) : light ? [27, 120, 55] : [102, 196, 128];
  const w = Math.sqrt(Math.abs(t));
  const mix = (i: number) => Math.round(middle[i] + (end[i] - middle[i]) * w);
  return `rgb(${mix(0)},${mix(1)},${mix(2)})`;
}

export class RodView {
  readonly canvas: HTMLCanvasElement;
  geometry: RodGeometry;
  private readonly context: CanvasRenderingContext2D;
  private readonly strip: HTMLCanvasElement;
  private readonly stripContext: CanvasRenderingContext2D;
  private basis: Float64Array[];
  private readonly values = new Float64Array(SAMPLES);
  private zones: Zones;

  constructor(canvas: HTMLCanvasElement, modes: number, zones: Zones) {
    this.canvas = canvas;
    this.zones = zones;
    this.context = canvas.getContext("2d")!;
    this.strip = document.createElement("canvas");
    this.strip.width = SAMPLES;
    this.strip.height = STRIP_ROWS;
    this.stripContext = this.strip.getContext("2d")!;
    this.basis = basisAt(modes, midpoints(SAMPLES));
    this.geometry = this.measure();
  }

  /** Switches the picture to a rod with another number of modes or other actuator zones. */
  configure(modes: number, zones: Zones): void {
    this.zones = zones;
    this.basis = basisAt(modes, midpoints(SAMPLES));
  }

  /** Lays the picture out for the current size of the canvas on the page. */
  measure(): RodGeometry {
    const { width, height } = fitCanvas(this.canvas, this.context);
    const margin = width < 520 ? 12 : 28;
    const stripHeight = Math.round(height * 0.22);
    this.geometry = {
      width,
      height,
      left: margin,
      right: width - margin,
      stripTop: 14,
      stripHeight,
      center: Math.round(height * 0.55),
      scale: height * 0.137,
      barHeight: 22,
      zoneTop: height - 58,
      arrow: height * 0.16,
    };
    return this.geometry;
  }

  /** Place along the rod (0 to 1) and temperature under a pointer event. */
  locate(event: PointerEvent): { x: number; value: number } {
    const box = this.canvas.getBoundingClientRect();
    const g = this.geometry;
    const px = ((event.clientX - box.left) / box.width) * g.width;
    const py = ((event.clientY - box.top) / box.height) * g.height;
    const x = Math.max(0, Math.min(1, (px - g.left) / (g.right - g.left)));
    const value = Math.max(-DISPLAY_RANGE, Math.min(DISPLAY_RANGE, (g.center - py) / g.scale));
    return { x, value };
  }

  /** Temperature profile at the drawing samples. */
  profile(coefficients: ArrayLike<number>): Float64Array {
    return synthesize(coefficients, this.basis, this.values);
  }

  clearHistory(): void {
    this.stripContext.clearRect(0, 0, this.strip.width, this.strip.height);
  }

  /** Adds the current profile as the newest row of the strip; older rows move up. */
  pushHistory(coefficients: ArrayLike<number>, light: boolean): void {
    const values = this.profile(coefficients);
    const context = this.stripContext;
    context.globalCompositeOperation = "copy";
    context.drawImage(this.strip, 0, -1);
    context.globalCompositeOperation = "source-over";
    const y = this.strip.height - 1;
    for (let j = 0; j < SAMPLES; j++) {
      context.fillStyle = temperatureColor(values[j], light);
      context.fillRect(j, y, 1, 1);
    }
  }

  /**
   * Draws the rod. `mark` is a place along the rod (0 to 1) to point at,
   * or null; it shows where a bump from the controls would land.
   */
  draw(coefficients: ArrayLike<number>, push: [number, number], light: boolean, drawing: boolean, mark: number | null): void {
    const g = this.geometry;
    const context = this.context;
    const values = this.profile(coefficients);
    const text = cssColor("--text");
    const muted = cssColor("--muted");
    const line = cssColor("--line");
    const span = g.right - g.left;
    context.clearRect(0, 0, g.width, g.height);

    // The last moments: place along the rod across, time upward, the present at the bottom edge.
    context.imageSmoothingEnabled = true;
    context.drawImage(this.strip, g.left, g.stripTop, span, g.stripHeight);
    context.strokeStyle = line;
    context.lineWidth = 1;
    context.strokeRect(g.left + 0.5, g.stripTop + 0.5, span - 1, g.stripHeight - 1);
    context.fillStyle = muted;
    context.font = "12px system-ui, sans-serif";
    context.textBaseline = "top";
    context.fillText("the last moments, newest at the bottom", g.left, g.stripTop + g.stripHeight + 4);

    // The bar, colored by temperature.
    const cell = span / SAMPLES;
    for (let j = 0; j < SAMPLES; j++) {
      context.fillStyle = temperatureColor(values[j], light);
      context.fillRect(g.left + j * cell, g.center - g.barHeight / 2, cell + 0.6, g.barHeight);
    }
    context.strokeStyle = line;
    context.strokeRect(g.left + 0.5, g.center - g.barHeight / 2 + 0.5, span - 1, g.barHeight - 1);

    // The temperature as a curve; the middle of the bar is the target.
    context.beginPath();
    for (let j = 0; j < SAMPLES; j++) {
      const clipped = Math.max(-DISPLAY_RANGE, Math.min(DISPLAY_RANGE, values[j]));
      const px = g.left + (j + 0.5) * cell;
      const py = g.center - clipped * g.scale;
      if (j === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    }
    context.strokeStyle = text;
    context.lineWidth = drawing ? 3 : 2.2;
    context.lineJoin = "round";
    context.stroke();

    if (mark !== null) {
      // A small pointer above the bar at the place the bump controls aim at.
      const px = g.left + mark * span;
      const top = g.center - g.barHeight / 2 - 4;
      context.fillStyle = text;
      context.beginPath();
      context.moveTo(px, top);
      context.lineTo(px - 6, top - 10);
      context.lineTo(px + 6, top - 10);
      context.closePath();
      context.fill();
    }

    // Actuator zones with their pushes.
    this.drawZone(this.zones.leader, push[0], cssColor("--blue"), "Blue", true);
    this.drawZone(this.zones.follower, push[1], cssColor("--orange"), "Orange", false);
  }

  private drawZone(interval: [number, number], push: number, color: string, label: string, square: boolean): void {
    const g = this.geometry;
    const context = this.context;
    const span = g.right - g.left;
    const x0 = g.left + interval[0] * span;
    const x1 = g.left + interval[1] * span;
    const middle = (x0 + x1) / 2;
    context.fillStyle = color;
    context.globalAlpha = 0.28;
    context.fillRect(x0, g.zoneTop, x1 - x0, 12);
    context.globalAlpha = 1;
    context.fillRect(x0, g.zoneTop + 12, x1 - x0, 3);

    // Marker and name: a square for Blue, a disc for Orange.
    const markerY = g.zoneTop + 34;
    if (square) context.fillRect(x0, markerY - 6, 12, 12);
    else {
      context.beginPath();
      context.arc(x0 + 6, markerY, 6, 0, 2 * Math.PI);
      context.fill();
    }
    context.fillStyle = cssColor("--text");
    context.font = "14px system-ui, sans-serif";
    context.textBaseline = "middle";
    context.fillText(label, x0 + 18, markerY);

    // The push as an arrow from the zone toward the rod; its length follows its strength.
    // It sits between the rod and the zone: upward for heating, downward for cooling.
    const length = g.arrow * Math.tanh(Math.abs(push) / 2.5);
    if (length < 1.5) return;
    const direction = push > 0 ? -1 : 1;
    const slotMiddle = (g.center + g.barHeight / 2 + g.zoneTop) / 2;
    const base = slotMiddle - (direction * length) / 2;
    const tip = slotMiddle + (direction * length) / 2;
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = 3;
    context.beginPath();
    context.moveTo(middle, base);
    context.lineTo(middle, tip);
    context.stroke();
    context.beginPath();
    context.moveTo(middle, tip + direction * 7);
    context.lineTo(middle - 6, tip);
    context.lineTo(middle + 6, tip);
    context.closePath();
    context.fill();
  }
}

/** A small line chart of one bill against time. */
export function drawTrace(canvas: HTMLCanvasElement, values: number[], top: number, colorName: string): void {
  const context = canvas.getContext("2d")!;
  const { width, height } = fitCanvas(canvas, context);
  context.clearRect(0, 0, width, height);
  if (values.length < 2 || top <= 0) return;
  context.beginPath();
  for (let i = 0; i < values.length; i++) {
    const px = (i / (values.length - 1)) * (width - 2) + 1;
    const py = height - 2 - (values[i] / top) * (height - 6);
    if (i === 0) context.moveTo(px, py);
    else context.lineTo(px, py);
  }
  context.strokeStyle = cssColor(colorName);
  context.lineWidth = 2;
  context.stroke();
}
