// The cubic rod as the Play page shows it: its rules, shapes and the text of
// its Details panel. This file and the data of the rod are fetched when a
// visitor first chooses the rod.

import { CubicData, CubicRod } from "./cubic";
import { definitions, formula, paragraph } from "./details";
import { PlayModel, closingNodes, costFormula, fetchData, growingShapes, settingRows, timeStepRow } from "./models";

/** A list of numbers in running text. */
function listed(values: number[]): string {
  return values.join(", ");
}

function describeCubic(data: CubicData, rod: CubicRod, body: HTMLElement): void {
  const model = data.model;
  const plan = data.rules.plan;
  const test = data.trusted.test;
  const equation = formula(
    "\\partial_t y = d\\,\\partial_{\\xi\\xi} y + \\gamma\\,y - \\kappa\\,y^3 + b_1(\\xi)\\,u_1(t) + b_2(\\xi)\\,u_2(t)",
    "y_t = d y_ξξ + γ y - κ y³ + b1(ξ) u1(t) + b2(ξ) u2(t)",
    true,
  );

  const [team] = rod.polynomials("team");
  const [rivals] = rod.polynomials("rivals");
  const [, orangeReply] = rod.polynomials("committed");
  const blueShapes = 1 + Math.max(...data.rules.committed.u1.monomials.flat());
  const warm = Math.sqrt(model.gamma / model.kappa);
  // The midpoint rule is exact for the cube of a sum of these cosines when it has enough points.
  const exact = 2 * model.cubic_points > 4 * (model.modes - 1);
  const gridTimes = plan.available ? plan.steps / plan.grid_every + 1 : 0;

  const polynomial = (terms: number, degree: number) =>
    `a polynomial of degree ${degree} in the coefficients of the wave shapes, with ${terms} terms`;

  const rows: [string, (string | Node)[]][] = [
    [
      "Parameters",
      [
        formula(
          `d = ${model.nu},\\; \\gamma = ${model.gamma},\\; \\kappa = ${model.kappa}`,
          `d = ${model.nu}, γ = ${model.gamma}, κ = ${model.kappa}`,
        ),
        ". Heat spreads with the coefficient d, and warm parts heat themselves at the rate γ. The cubic term pulls the temperature back, and the pull grows with the cube of the temperature. Near rest, wave shape k grows at the rate ",
        formula("\\gamma - d\\,k^2\\pi^2", "γ - d k² π²"),
        `, which is positive for the first ${growingShapes(model)} shapes. Left alone, the rod goes to a state away from rest, for example to the temperature `,
        formula("\\sqrt{\\gamma/\\kappa}", "√(γ/κ)"),
        `, about ${warm.toFixed(2)}, everywhere.`,
      ],
    ],
    ...settingRows(
      model,
      ` The cubic term is evaluated at ${model.cubic_points} midpoints along the rod and projected back onto the wave shapes.${exact ? " With this many points the projection is exact." : ""}`,
    ),
    timeStepRow(data.step),
    ["No one steers", ["Both pushes are zero."]],
    [
      "Team",
      [
        `Each push is ${polynomial(team.terms, team.degree)}. The two laws come from the Taylor expansion of degree ${team.degree + 1} of the team's value function around the rest state. The team minimizes the sum of the two bills. The linear parts of the two laws are the team's matrix gains on the simple rod.`,
      ],
    ],
    [
      "Rivals",
      [
        `Each push is ${polynomial(rivals.terms, rivals.degree)}. The two laws come from the Taylor expansion of degree ${rivals.degree + 1} of the two value functions of a feedback Nash equilibrium around the rest state. Cut off at this degree, the two laws are an approximate equilibrium near the rest state and not an exact one. The linear parts of the two laws are the rivals' matrix gains on the simple rod.`,
      ],
    ],
    [
      "Blue announces a plan",
      plan.available
        ? [
            `Blue's push is a function of time. It was computed in advance for each preset shape, for the time from 0 to ${plan.horizon}, and is stored at ${gridTimes} times with linear interpolation between them. Orange's push is its best reply along the planned path of the rod, plus a correction that is linear in the distance of the rod from that path. After the time ${plan.horizon} Blue's push is zero and Orange uses a fixed matrix gain. No plan exists for a shape that you draw.`,
          ]
        : ["No plan is stored for this rod."],
    ],
    [
      "Blue commits to a rule",
      [
        `Blue keeps the matrix gain that it commits to on the simple rod, so its push is a weighted sum of the first ${blueShapes} coefficients. Orange's push is ${polynomial(orangeReply.terms, orangeReply.degree)}. It comes from the Taylor expansion of degree ${orangeReply.degree + 1} of the value function of Orange's problem with Blue's rule built into the equation.`,
      ],
    ],
    [
      "Range of validity",
      [
        `The polynomial laws are expansions around the rest state, so they are valid near it. The size of a state is the root mean square of the temperature along the rod, which is its L2 norm. Under Team, Rivals and "Blue commits to a rule", the page keeps every start and every bump within the size ${data.trusted.radius} and pauses a run beyond the size ${data.trusted.pause_radius}. Both numbers come from a test with ${test.directions} random starting shapes at each of the sizes ${listed(test.radii)}. A size behaves when every run from it settles and never exceeds ${test.growth_limit} times its start. Every size up to ${data.trusted.pause_radius} behaves. The trusted size ${data.trusted.radius} is the largest one for which, in addition, every tested size up to ${test.margin} times it behaves and no player can save more than ${Number((test.reoptimization_gain_limit * 100).toPrecision(6))} percent of its bill by optimizing again against the other's law. Under a plan Blue's push does not depend on the state and Orange's depends on it linearly, and the cubic term keeps the rod bounded from every start, so no such range is needed.`,
      ],
    ],
  ];

  body.replaceChildren(
    paragraph(
      "The rod that fights back is a reaction-diffusion equation with a cubic term, for the temperature y at the place ξ, between 0 and 1, and the time t.",
    ),
    equation,
    paragraph("No heat flows through the two ends. Each bill is a cost functional, for player i with the other player j."),
    costFormula(model),
    definitions(rows),
    ...closingNodes(),
  );
}

/** The cubic rod with the rules, shapes and settings of its data file. */
export function cubicModel(data: CubicData): PlayModel {
  const rod = new CubicRod(data);
  return {
    rod,
    profiles: data.profiles,
    defaultProfile: data.default_profile,
    zones: { leader: data.model.leader_interval, follower: data.model.follower_interval },
    unsteered: {
      gloss: "The rod drifts away from rest and stays away. This is why control is needed.",
      sentence: "Nobody is steering. The rod heats or cools until it fights back, and then it stays away from rest. Both bills keep growing.",
    },
    planCaption: "Blue's plan was worked out in advance for this starting shape. A bump does not change it.",
    missingLaw: (rule) => (rule === "plan" ? "For this rod a plan is worked out in advance, so it exists for the preset shapes only." : ""),
    describe: (body) => describeCubic(data, rod, body),
  };
}

export async function loadCubicModel(): Promise<PlayModel> {
  return cubicModel(await fetchData<CubicData>("play-cubic.json"));
}
