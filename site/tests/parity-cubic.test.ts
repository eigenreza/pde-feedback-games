// The page's integrator and rules for the cubic rod against the reference
// runs computed in Python.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CubicData, CubicRod } from "../src/cubic";
import { Rule, Simulation } from "../src/sim";
import { bumpCoefficients } from "../src/shapes";

const results = resolve(__dirname, "..", "..", "results", "site");
const data = JSON.parse(readFileSync(resolve(results, "play_cubic.json"), "utf-8")) as CubicData;
const exported = JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", "play-cubic.json"), "utf-8")) as CubicData;
const parity = JSON.parse(readFileSync(resolve(results, "play_cubic_parity.json"), "utf-8")) as {
  bump: { center: number; width: number; amplitude: number; coefficients: number[] };
  cases: { rule: Rule; profile: string; t_end: number; kick_time: number; record_every: number; frames: number[][]; final_controls: number[] }[];
};

const TOLERANCE = 1e-9;
const rod = new CubicRod(exported);

function close(actual: number, expected: number, scale: number): boolean {
  return Math.abs(actual - expected) <= TOLERANCE * Math.max(1, scale);
}

describe("simulation parity of the cubic rod with the reference runs", () => {
  it("has a reference run for every set of rules, and one that passes the end of the plan", () => {
    expect(new Set(parity.cases.map((reference) => reference.rule)).size).toBe(5);
    const horizon = exported.rules.plan.horizon;
    expect(parity.cases.some((reference) => reference.rule === "plan" && reference.kick_time < horizon && reference.t_end > horizon)).toBe(true);
  });

  for (const reference of parity.cases) {
    it(`${reference.rule} from ${reference.profile}, with a bump at time ${reference.kick_time}, to time ${reference.t_end}`, () => {
      const simulation = new Simulation(rod, reference.rule, exported.profiles[reference.profile], reference.profile);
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

  it("projects the bump as the reference does", () => {
    const { center, width, amplitude, coefficients } = parity.bump;
    const own = bumpCoefficients(exported.model.modes, center, width, amplitude);
    for (let i = 0; i < coefficients.length; i++) expect(Math.abs(own[i] - coefficients[i])).toBeLessThan(1e-12);
  });
});

describe("exported data of the cubic rod", () => {
  it("holds the model, the time step, the rules, the profiles and the trusted radii of the result file", () => {
    expect(exported.model).toEqual(data.model);
    expect(exported.step).toEqual(data.step);
    expect(exported.stepper).toEqual(data.stepper);
    expect(exported.cost_stepper).toEqual(data.cost_stepper);
    expect(exported.rules).toEqual(data.rules);
    expect(exported.profiles).toEqual(data.profiles);
    expect(exported.default_profile).toEqual(data.default_profile);
    expect(exported.trusted.radius).toEqual(data.trusted.radius);
    expect(exported.trusted.pause_radius).toEqual(data.trusted.pause_radius);
    expect(exported.bills).toEqual(data.bills);
  });
});
