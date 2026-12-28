// The parts of the cubic rod one by one: its polynomial laws, its cubic
// term, its stored plans, and what the page says about it.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CubicData, CubicRod, Polynomial, StoredLaw, evaluateStored } from "../src/cubic";
import { PlayData } from "../src/linear";
import { project } from "../src/shapes";
import { norm, Rule, RULES, Simulation } from "../src/sim";

const folder = resolve(__dirname, "..", "public", "data");
const data = JSON.parse(readFileSync(resolve(folder, "play-cubic.json"), "utf-8")) as CubicData;
const linear = JSON.parse(readFileSync(resolve(folder, "play-linear.json"), "utf-8")) as PlayData;
const rod = new CubicRod(data);
const n = data.model.modes;
const FEEDBACK = ["team", "rivals", "committed"] as const;

/** A repeatable sequence of numbers between -1 and 1. */
function sequence(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return (2 * state) / 4294967296 - 1;
  };
}

function randomState(next: () => number, size: number): Float64Array {
  return Float64Array.from({ length: n + 4 }, (_, i) => (i < n ? (size * next()) / (1 + i) : 0));
}

describe("polynomial laws", () => {
  it("evaluates a small polynomial with every kind of term", () => {
    const law: StoredLaw = {
      monomials: [[0], [2], [0, 1], [0, 0, 0], [0, 1, 2], [1, 2, 2], [2, 1, 0], [0, 0, 1, 2]],
      coefficients: [2, -3, 5, 7, 11, -13, 0.5, 17],
    };
    const [a, b, c] = [0.5, -2, 3];
    const expected = 2 * a - 3 * c + 5 * a * b + 7 * a * a * a + 11 * a * b * c - 13 * b * c * c + 0.5 * a * b * c + 17 * a * a * b * c;
    const polynomial = new Polynomial(law, 3);
    expect(polynomial.evaluate([a, b, c])).toBeCloseTo(expected, 12);
    expect(evaluateStored(law, [a, b, c])).toBeCloseTo(expected, 12);
    expect(polynomial.terms).toBe(8);
    expect(polynomial.degree).toBe(4);
  });

  it("is zero for a law without terms", () => {
    expect(new Polynomial({ monomials: [], coefficients: [] }, 4).evaluate([1, 2, 3, 4])).toBe(0);
  });

  it("gives the value of every stored law, term by term, at random states", () => {
    const next = sequence(7);
    for (const rule of FEEDBACK) {
      for (const player of ["u1", "u2"] as const) {
        const stored = data.rules[rule][player];
        const polynomial = new Polynomial(stored, n);
        expect(polynomial.terms).toBe(stored.monomials.length);
        for (let trial = 0; trial < 20; trial++) {
          const x = randomState(next, 0.6);
          const expected = evaluateStored(stored, x);
          expect(Math.abs(polynomial.evaluate(x) - expected)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(expected)));
        }
      }
    }
  });

  it("stores each index list in increasing order, with degrees one and three only", () => {
    for (const rule of FEEDBACK) {
      for (const player of ["u1", "u2"] as const) {
        for (const indices of data.rules[rule][player].monomials) {
          expect([1, 3]).toContain(indices.length);
          expect(indices).toEqual([...indices].sort((a, b) => a - b));
        }
      }
    }
  });

  it("has the matrix gains of the simple rod as its linear part", () => {
    for (const rule of FEEDBACK) {
      const gains = [linear.rules[rule].k1, linear.rules[rule].k2];
      (["u1", "u2"] as const).forEach((player, which) => {
        const stored = data.rules[rule][player];
        const part = new Float64Array(n);
        stored.monomials.forEach((indices, m) => {
          if (indices.length === 1) part[indices[0]] += stored.coefficients[m];
        });
        for (let i = 0; i < n; i++) expect(Math.abs(part[i] + gains[which][i])).toBeLessThan(1e-9);
      });
    }
  });
});

describe("the cubic term", () => {
  it("is the projection of the cube of the temperature", () => {
    const next = sequence(11);
    for (let trial = 0; trial < 5; trial++) {
      const x = randomState(next, 1);
      const own = new Float64Array(n + 4);
      rod.reaction(x, own);
      const temperature = (place: number) => {
        let sum = x[0];
        for (let k = 1; k < n; k++) sum += x[k] * Math.SQRT2 * Math.cos(k * Math.PI * place);
        return sum;
      };
      const expected = project(n, (place) => temperature(place) ** 3);
      for (let k = 0; k < n; k++) expect(Math.abs(own[k] + data.model.kappa * expected[k])).toBeLessThan(1e-11);
    }
  });

  it("holds a hot rod back and leaves the bills alone", () => {
    const x = new Float64Array(n + 4);
    x[0] = 1.2;
    const out = new Float64Array(n + 4);
    rod.reaction(x, out);
    expect(out[0]).toBeCloseTo(-data.model.kappa * 1.2 ** 3, 12);
    for (let i = n; i < n + 4; i++) expect(out[i]).toBe(0);
  });
});

describe("the stored plans", () => {
  const plan = data.rules.plan;
  const span = 2 * plan.grid_every;
  const last = plan.steps / plan.grid_every;

  /** Orange's push from the numbers of one grid row, as the data file defines it. */
  function replyAt(profile: string, row: number, x: ArrayLike<number>): number {
    const schedule = plan.schedules[profile];
    const change = schedule.gain_change[row] ?? new Array<number>(n).fill(0);
    let reply = schedule.u2[row];
    for (let j = 0; j < n; j++) reply -= (plan.gain[j] + change[j]) * (x[j] - schedule.path[row][j]);
    return reply;
  }

  it("cover the horizon on a grid that the time steps hit", () => {
    expect(plan.available).toBe(true);
    expect(plan.steps * data.step).toBeCloseTo(plan.horizon, 12);
    expect(plan.steps % plan.grid_every).toBe(0);
    for (const profile of Object.keys(data.profiles)) {
      const schedule = plan.schedules[profile];
      expect(schedule.u1.length).toBe(last + 1);
      expect(schedule.u2.length).toBe(last + 1);
      expect(schedule.path.length).toBe(last + 1);
      expect(schedule.gain_change.length).toBeLessThanOrEqual(last + 1);
      // The plan starts at the preset shape.
      for (let j = 0; j < n; j++) expect(Math.abs(schedule.path[0][j] - data.profiles[profile][j])).toBeLessThan(1e-8);
    }
  });

  it("are read at a grid time without interpolation, and in between with linear weights", () => {
    const next = sequence(3);
    const profile = "two-humps";
    const schedule = plan.schedules[profile];
    const law = rod.law("plan", data.profiles[profile], profile);
    const out: [number, number] = [0, 0];
    const x = randomState(next, 0.3);
    law.evaluate(0, x, out);
    expect(out[0]).toBe(schedule.u1[0]);
    expect(out[1]).toBeCloseTo(replyAt(profile, 0, x), 12);
    // Stage 1 of the second step is three eighths of the way from grid time 0 to grid time 1.
    law.advance?.();
    law.evaluate(1, x, out);
    const w = 3 / span;
    expect(out[0]).toBeCloseTo((1 - w) * schedule.u1[0] + w * schedule.u1[1], 12);
    let reply = (1 - w) * schedule.u2[0] + w * schedule.u2[1];
    for (let j = 0; j < n; j++) {
      const planned = (1 - w) * schedule.path[0][j] + w * schedule.path[1][j];
      const change = (1 - w) * schedule.gain_change[0][j] + w * schedule.gain_change[1][j];
      reply -= (plan.gain[j] + change) * (x[j] - planned);
    }
    expect(out[1]).toBeCloseTo(reply, 12);
  });

  it("end at the last grid time, after which Blue is silent and Orange uses its gain alone", () => {
    const next = sequence(5);
    for (const profile of Object.keys(data.profiles)) {
      const schedule = plan.schedules[profile];
      const law = rod.law("plan", data.profiles[profile], profile);
      const out: [number, number] = [0, 0];
      const x = randomState(next, 0.3);
      for (let index = 0; index < plan.steps - 1; index++) law.advance?.();
      // The last stage of the last planned step reads the last grid row, where no change of the gain is stored.
      law.evaluate(2, x, out);
      expect(schedule.gain_change.length).toBeLessThan(last + 1);
      expect(out[0]).toBe(schedule.u1[last]);
      expect(out[1]).toBeCloseTo(replyAt(profile, last, x), 12);
      // The middle of that step still lies between the last two grid rows.
      law.evaluate(1, x, out);
      const w = (span - 1) / span;
      expect(out[0]).toBeCloseTo((1 - w) * schedule.u1[last - 1] + w * schedule.u1[last], 12);
      // From the next step on the plan is over.
      law.advance?.();
      for (const stage of [0, 1, 2]) {
        law.evaluate(stage, x, out);
        let alone = 0;
        for (let j = 0; j < n; j++) alone -= plan.gain[j] * x[j];
        expect(out[0]).toBe(0);
        expect(out[1]).toBeCloseTo(alone, 12);
      }
    }
  });

  it("are not changed by a bump: Blue's pushes are the same with and without one, and Orange's are not", () => {
    const profile = data.default_profile;
    const pushes = (bumped: boolean) => {
      const simulation = new Simulation(rod, "plan", data.profiles[profile], profile);
      const blue: number[] = [];
      const orange: number[] = [];
      for (let index = 0; index < 1200; index++) {
        if (bumped && index === 200) simulation.bump(project(n, (place) => 0.4 * Math.exp(-(((place - 0.3) / 0.06) ** 2))));
        blue.push(simulation.push[0]);
        orange.push(simulation.push[1]);
        simulation.advance();
      }
      return { blue, orange };
    };
    const plain = pushes(false);
    const kicked = pushes(true);
    expect(Math.max(...plain.blue.map((value, index) => Math.abs(value - kicked.blue[index])))).toBe(0);
    expect(Math.max(...plain.orange.map((value, index) => Math.abs(value - kicked.orange[index])))).toBeGreaterThan(0.1);
  });

  it("exist for the preset shapes only", () => {
    for (const profile of Object.keys(data.profiles)) expect(rod.hasLaw("plan", profile)).toBe(true);
    expect(rod.hasLaw("plan", null)).toBe(false);
    expect(rod.hasLaw("plan", "some other shape")).toBe(false);
    expect(() => rod.law("plan", data.profiles[data.default_profile], null)).toThrow();
    for (const rule of RULES) if (rule !== "plan") expect(rod.hasLaw(rule, null)).toBe(true);
  });
});

describe("the trusted range", () => {
  it("applies to the polynomial laws and to no other rules", () => {
    for (const rule of RULES) {
      const trusted = rod.trustedFor(rule);
      if ((FEEDBACK as readonly Rule[]).includes(rule)) {
        expect(trusted).toEqual({ radius: data.trusted.radius, pauseRadius: data.trusted.pause_radius });
      } else expect(trusted).toBeNull();
    }
    expect(data.trusted.radius).toBeLessThan(data.trusted.pause_radius);
  });

  it("holds every preset shape", () => {
    for (const profile of Object.values(data.profiles)) expect(norm(profile, n)).toBeLessThanOrEqual(data.trusted.radius);
  });
});

describe("what the page says about the cubic rod", () => {
  /** The two bills once the run has reached the time at which the data file records them. */
  function finalBills(rule: Rule, profile: string): [number, number] {
    const simulation = new Simulation(rod, rule, data.profiles[profile], profile);
    const steps = Math.round(data.bill_time / data.step);
    for (let index = 0; index < steps; index++) simulation.advance();
    return simulation.bills();
  }

  it("arrives at the recorded bills from the default shape under every set of rules that steers", () => {
    for (const rule of ["team", "rivals", "plan", "committed"] as Rule[]) {
      const recorded = data.bills[rule][data.default_profile]!;
      const own = finalBills(rule, data.default_profile);
      expect(Math.abs(own[0] - recorded[0])).toBeLessThan(1e-9);
      expect(Math.abs(own[1] - recorded[1])).toBeLessThan(1e-9);
    }
  }, 60_000);

  it("opens on a shape for which Blue pays no more under its rule than as a rival, and Orange pays more", () => {
    const committed = data.bills.committed[data.default_profile]!;
    const rivals = data.bills.rivals[data.default_profile]!;
    expect(committed[0]).toBeLessThanOrEqual(rivals[0]);
    expect(committed[1]).toBeGreaterThan(rivals[1]);
  });

  it("has a shape on which Blue's rule costs Blue more than playing as a rival", () => {
    const worse = Object.keys(data.profiles).filter((profile) => data.bills.committed[profile]![0] > data.bills.rivals[profile]![0]);
    expect(worse.length).toBeGreaterThan(0);
  });

  it("goes to a state away from rest when no one steers, and stays inside the picture", () => {
    const simulation = new Simulation(rod, "none", data.profiles[data.default_profile], data.default_profile);
    for (let index = 0; index < 2000; index++) simulation.advance();
    const warm = Math.sqrt(data.model.gamma / data.model.kappa);
    expect(simulation.state[0]).toBeCloseTo(warm, 6);
    expect(norm(simulation.state, n)).toBeCloseTo(warm, 6);
    const before = simulation.bills();
    for (let index = 0; index < 200; index++) simulation.advance();
    expect(simulation.bills()[0]).toBeGreaterThan(before[0]);
    expect(simulation.bills()[1]).toBeGreaterThan(before[1]);
  });
});
