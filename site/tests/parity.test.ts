// The page's integrator and rules against the reference runs computed in Python.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { LinearRod, PlayData } from "../src/linear";
import { Rule, Simulation } from "../src/sim";
import { bumpCoefficients, project } from "../src/shapes";

const results = resolve(__dirname, "..", "..", "results", "site");
const data = JSON.parse(readFileSync(resolve(results, "play_linear.json"), "utf-8")) as PlayData;
const exported = JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", "play-linear.json"), "utf-8")) as PlayData;
const parity = JSON.parse(readFileSync(resolve(results, "play_parity.json"), "utf-8")) as {
  bump: { center: number; width: number; amplitude: number; coefficients: number[] };
  cases: { rule: Rule; profile: string; t_end: number; kick_time: number; record_every: number; frames: number[][]; final_controls: number[] }[];
};

const TOLERANCE = 1e-9;
const rod = new LinearRod(exported);

function close(actual: number, expected: number, scale: number): boolean {
  return Math.abs(actual - expected) <= TOLERANCE * Math.max(1, scale);
}

describe("simulation parity with the reference runs", () => {
  for (const reference of parity.cases) {
    it(`${reference.rule} from ${reference.profile}, with a bump`, () => {
      const simulation = new Simulation(rod, reference.rule, exported.profiles[reference.profile]);
      const steps = Math.round(reference.t_end / exported.step);
      const kickStep = Math.round(reference.kick_time / exported.step);
      let frame = 0;
      for (let index = 0; index < steps; index++) {
        if (index === kickStep) simulation.bump(parity.bump.coefficients);
        simulation.advance();
        if ((index + 1) % reference.record_every === 0) {
          const expected = reference.frames[frame++];
          const scale = Math.max(...expected.map(Math.abs));
          for (let i = 0; i < expected.length; i++) {
            expect(close(simulation.state[i], expected[i], scale), `step ${index + 1}, entry ${i}: ${simulation.state[i]} against ${expected[i]}`).toBe(true);
          }
        }
      }
      expect(frame).toBe(reference.frames.length);
      const scale = Math.max(...reference.final_controls.map(Math.abs));
      expect(close(simulation.push[0], reference.final_controls[0], scale)).toBe(true);
      expect(close(simulation.push[1], reference.final_controls[1], scale)).toBe(true);
    });
  }
});

describe("shapes", () => {
  it("projects the bump as the reference does", () => {
    const { center, width, amplitude, coefficients } = parity.bump;
    const own = bumpCoefficients(exported.model.modes, center, width, amplitude);
    for (let i = 0; i < coefficients.length; i++) expect(Math.abs(own[i] - coefficients[i])).toBeLessThan(1e-12);
  });

  it("reproduces the preset profiles", () => {
    const presets: Record<string, (x: number) => number> = {
      "one-hump": (x) => Math.exp(-(((x - 0.5) / 0.15) ** 2)),
      "two-humps": (x) => Math.exp(-(((x - 0.25) / 0.1) ** 2)) - Math.exp(-(((x - 0.75) / 0.1) ** 2)),
      tilt: (x) => x - 0.5,
      ripple: (x) => 0.5 * Math.cos(5 * Math.PI * x),
    };
    for (const [name, profile] of Object.entries(presets)) {
      const own = project(exported.model.modes, profile);
      const expected = exported.profiles[name];
      for (let i = 0; i < expected.length; i++) expect(Math.abs(own[i] - expected[i])).toBeLessThan(1e-12);
    }
  });
});

describe("exported data", () => {
  it("is the result file, entry for entry", () => {
    for (const key of Object.keys(exported) as (keyof PlayData)[]) expect(exported[key]).toEqual(data[key]);
  });

  it("opens on a profile for which Blue's bill under its rule is not above its bill as a rival", () => {
    const run = (rule: Rule) => {
      const simulation = new Simulation(rod, rule, exported.profiles[exported.default_profile]);
      for (let index = 0; index < 4000; index++) simulation.advance();
      return simulation.bills()[0];
    };
    expect(run("committed")).toBeLessThanOrEqual(run("rivals"));
  });
});
