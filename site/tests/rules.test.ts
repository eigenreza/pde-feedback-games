// What the sentences of the Play page say about plans, rules and bumps,
// checked on the simulation itself.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { LinearRod, PlayData } from "../src/linear";
import { bumpCoefficients } from "../src/shapes";
import { norm, Rule, RULES, shareWithin, Simulation } from "../src/sim";

const data = JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", "play-linear.json"), "utf-8")) as PlayData;
const rod = new LinearRod(data);
const start = data.profiles[data.default_profile];
const bump = bumpCoefficients(data.model.modes, 0.3, 0.06, 0.4);
const BUMP_STEP = 200;
const STEPS = 1200;

/** Blue's and Orange's pushes at every step of a run, with or without one bump. */
function pushes(rule: Rule, bumped: boolean): { blue: number[]; orange: number[]; simulation: Simulation } {
  const simulation = new Simulation(rod, rule, start);
  const blue: number[] = [];
  const orange: number[] = [];
  for (let index = 0; index < STEPS; index++) {
    if (bumped && index === BUMP_STEP) simulation.bump(bump);
    blue.push(simulation.push[0]);
    orange.push(simulation.push[1]);
    simulation.advance();
  }
  return { blue, orange, simulation };
}

function largestDifference(a: number[], b: number[]): number {
  return Math.max(...a.map((value, index) => Math.abs(value - b[index])));
}

describe("plans, rules and bumps", () => {
  it("under a plan Blue's pushes are the same with and without a bump, and Orange's are not", () => {
    const plain = pushes("plan", false);
    const kicked = pushes("plan", true);
    expect(largestDifference(plain.blue, kicked.blue)).toBe(0);
    expect(largestDifference(plain.orange, kicked.orange)).toBeGreaterThan(0.1);
  });

  it("under a rule both players react to a bump in the same step", () => {
    for (const rule of ["team", "rivals", "committed"] as Rule[]) {
      const plain = pushes(rule, false);
      const kicked = pushes(rule, true);
      expect(Math.abs(plain.blue[BUMP_STEP] - kicked.blue[BUMP_STEP]), rule).toBeGreaterThan(0.05);
      expect(Math.abs(plain.orange[BUMP_STEP] - kicked.orange[BUMP_STEP]), rule).toBeGreaterThan(0.01);
    }
  });

  it("with no one steering both pushes stay zero and the rod grows", () => {
    const run = pushes("none", false);
    expect(Math.max(...run.blue.map(Math.abs), ...run.orange.map(Math.abs))).toBe(0);
    expect(Math.abs(run.simulation.state[0])).toBeGreaterThan(Math.abs(start[0]));
  });

  it("every set of rules that steers brings the bumped rod back to rest", () => {
    for (const rule of RULES.filter((name) => name !== "none")) {
      const simulation = new Simulation(rod, rule, start);
      for (let index = 0; index < 4000; index++) {
        if (index === BUMP_STEP) simulation.bump(bump);
        simulation.advance();
      }
      const size = Math.max(...Array.from(simulation.state.subarray(0, simulation.modes), Math.abs));
      expect(size, rule).toBeLessThan(1e-3);
    }
  });

  it("the linear rod has a law for every set of rules and every start", () => {
    for (const rule of RULES) {
      expect(rod.hasLaw()).toBe(true);
      expect(() => rod.law(rule, start)).not.toThrow();
    }
    for (const rule of RULES) expect(rod.trustedFor(rule)).toBeNull();
  });
});

describe("keeping a bump within a trusted radius", () => {
  const state = [0.3, -0.4, 0];
  const kick = [0.6, 0.2, 0.5];

  it("keeps a bump whole when the bumped state is inside the radius", () => {
    expect(shareWithin(state, kick, 3, 2)).toBe(1);
  });

  it("reduces a bump so that the bumped state lies on the radius", () => {
    const share = shareWithin(state, kick, 3, 0.8);
    expect(share).toBeGreaterThan(0);
    expect(share).toBeLessThan(1);
    const bumped = state.map((value, index) => value + share * kick[index]);
    expect(norm(bumped, 3)).toBeCloseTo(0.8, 12);
  });

  it("refuses a bump that leads further away from a state outside the radius, and keeps one that leads back", () => {
    expect(shareWithin(state, kick, 3, 0.4)).toBe(0);
    expect(shareWithin(state, [-0.2, 0.3, 0], 3, 0.4)).toBe(1);
  });
});
