// The cosine shapes that describe the rod, and conversions between a
// temperature profile along the rod and its coefficients.

const QUADRATURE_POINTS = 4096;

/** Values of the first `modes` basis functions at the points x: 1, then sqrt(2) cos(k pi x). */
export function basisAt(modes: number, x: ArrayLike<number>): Float64Array[] {
  const out: Float64Array[] = [];
  for (let k = 0; k < modes; k++) {
    const row = new Float64Array(x.length);
    for (let j = 0; j < x.length; j++) row[j] = k === 0 ? 1 : Math.SQRT2 * Math.cos(k * Math.PI * x[j]);
    out.push(row);
  }
  return out;
}

/** Midpoints of `count` equal cells of the rod. */
export function midpoints(count: number): Float64Array {
  const out = new Float64Array(count);
  for (let j = 0; j < count; j++) out[j] = (j + 0.5) / count;
  return out;
}

/** Coefficients of a function of the place along the rod, by the midpoint rule. */
export function project(modes: number, profile: (x: number) => number, points = QUADRATURE_POINTS): Float64Array {
  const x = midpoints(points);
  const values = new Float64Array(points);
  for (let j = 0; j < points; j++) values[j] = profile(x[j]);
  const out = new Float64Array(modes);
  for (let k = 0; k < modes; k++) {
    let sum = 0;
    for (let j = 0; j < points; j++) sum += values[j] * (k === 0 ? 1 : Math.SQRT2 * Math.cos(k * Math.PI * x[j]));
    out[k] = sum / points;
  }
  return out;
}

/** Coefficients of the bump amplitude * exp(-((x - center) / width)^2). */
export function bumpCoefficients(modes: number, center: number, width: number, amplitude: number): Float64Array {
  return project(modes, (x) => amplitude * Math.exp(-(((x - center) / width) ** 2)));
}

/** Temperature at the sample points whose basis values are given. */
export function synthesize(coefficients: ArrayLike<number>, basis: Float64Array[], out: Float64Array): Float64Array {
  out.fill(0);
  for (let k = 0; k < basis.length; k++) {
    const c = coefficients[k];
    if (c === 0) continue;
    const row = basis[k];
    for (let j = 0; j < out.length; j++) out[j] += c * row[j];
  }
  return out;
}

/** Coefficients of a profile given by its values at equally spaced midpoints. */
export function projectSamples(modes: number, samples: ArrayLike<number>): Float64Array {
  const count = samples.length;
  const out = new Float64Array(modes);
  for (let k = 0; k < modes; k++) {
    let sum = 0;
    for (let j = 0; j < count; j++) {
      const x = (j + 0.5) / count;
      sum += samples[j] * (k === 0 ? 1 : Math.SQRT2 * Math.cos(k * Math.PI * x));
    }
    out[k] = sum / count;
  }
  return out;
}
