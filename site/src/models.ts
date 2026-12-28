// A rod as the Play page shows it: the reduced model with its rules, the
// starting shapes, where the two controllers push, and the text of the
// Details panel. The page works with any object of the type PlayModel, and
// offers one rod per entry of the list of sources.

import { definitions, formula, paragraph } from "./details";
import { LinearRod, ModelData, PlayData } from "./linear";
import { DocName, docLink, paperList } from "./links";
import { Zones } from "./rod";
import { RodModel, Rule } from "./sim";

export interface PlayModel {
  readonly rod: RodModel;
  /** Mode coefficients of the preset starting shapes. */
  readonly profiles: Record<string, ArrayLike<number>>;
  readonly defaultProfile: string;
  readonly zones: Zones;
  /** What the page says about this rod when no one steers: under the control, and under the bills during a run. */
  readonly unsteered: { gloss: string; sentence: string };
  /** The line under the rules that says where Blue's plan comes from. */
  readonly planCaption: string;
  /** One plain line that says why a set of rules has no law for a shape the visitor draws. */
  missingLaw(rule: Rule): string;
  /** Fills the Details panel of the Play page. */
  describe(body: HTMLElement): void;
}

/** A rod that the page offers. Its data are fetched when the visitor first chooses it. */
export interface ModelSource {
  readonly key: string;
  /** Name of the rod on the control that switches between rods, and one plain line about it. */
  readonly label: string;
  readonly gloss: string;
  load(): Promise<PlayModel>;
}

type Row = [string, (string | Node)[]];

const DOCS: DocName[] = ["setting", "solution-concepts", "linear-quadratic", "value-functions", "evaluation", "site", "reproduction"];

function interval(range: [number, number]): HTMLElement {
  return formula(`${range[0]} < \\xi < ${range[1]}`, `${range[0]} < ξ < ${range[1]}`);
}

/** The cost functional of player i, with the price of the other player's effort only where the model has one. */
export function costFormula(model: ModelData): HTMLElement {
  const crossPrices = model.s1 !== 0 || model.s2 !== 0;
  return formula(
    crossPrices
      ? "J_i = \\int_0^\\infty \\Big( \\lVert C_i\\,y(t) \\rVert^2 + r_i\\,u_i(t)^2 + s_i\\,u_j(t)^2 \\Big)\\,dt"
      : "J_i = \\int_0^\\infty \\Big( \\lVert C_i\\,y(t) \\rVert^2 + r_i\\,u_i(t)^2 \\Big)\\,dt",
    crossPrices ? "J_i = ∫ ( ‖C_i y(t)‖² + r_i u_i(t)² + s_i u_j(t)² ) dt" : "J_i = ∫ ( ‖C_i y(t)‖² + r_i u_i(t)² ) dt",
    true,
  );
}

/** Number of wave shapes that grow near rest when no one steers. */
export function growingShapes(model: ModelData): number {
  return model.eigenvalues.filter((rate) => rate > 0).length;
}

/** The rows of Details that both rods share: where the players push, what they pay, and the wave shapes. */
export function settingRows(model: ModelData, afterShapes: string): Row[] {
  const crossPrices = model.s1 !== 0 || model.s2 !== 0;
  const prices = crossPrices
    ? formula(`r_1 = ${model.r1},\\; r_2 = ${model.r2},\\; s_1 = ${model.s1},\\; s_2 = ${model.s2}`, `r1 = ${model.r1}, r2 = ${model.r2}, s1 = ${model.s1}, s2 = ${model.s2}`)
    : formula(`r_1 = ${model.r1},\\; r_2 = ${model.r2}`, `r1 = ${model.r1}, r2 = ${model.r2}`);
  return [
    ["Blue pushes on", [interval(model.leader_interval), ", with smoothed edges. Blue's push is ", formula("u_1", "u1"), "."]],
    ["Orange pushes on", [interval(model.follower_interval), ", with smoothed edges. Orange's push is ", formula("u_2", "u2"), "."]],
    [
      "Blue's bill",
      ["The cost functional ", formula("J_1", "J_1"), ". It counts the squared temperature over the whole rod and Blue's squared push, added up over time."],
    ],
    [
      "Orange's bill",
      [
        "The cost functional ",
        formula("J_2", "J_2"),
        ". It counts the squared temperature over ",
        interval(model.follower_region),
        " and Orange's squared push, added up over time.",
      ],
    ],
    ["Prices of effort", [prices, "."]],
    [
      "Wave shapes",
      [
        `The rod is described by ${model.modes} cosine modes, `,
        formula("\\varphi_0 = 1,\\; \\varphi_k(\\xi) = \\sqrt{2}\\cos(k\\pi\\xi)", "φ_0 = 1, φ_k(ξ) = √2 cos(k π ξ)"),
        `. The page follows their coefficients.${afterShapes}`,
      ],
    ],
  ];
}

export function timeStepRow(step: number): Row {
  return [
    "Time step",
    [
      `${step}, with an exponential Runge-Kutta scheme of fourth order that treats the linear part exactly. The step is fixed. On a slow device a run takes longer on screen, and its result does not change.`,
    ],
  ];
}

/** The end of every Details panel: how the page is tested, the documentation pages and the papers. */
export function closingNodes(): Node[] {
  const docs = document.createElement("ul");
  for (const name of DOCS) {
    const item = document.createElement("li");
    item.append(docLink(name));
    docs.append(item);
  }
  return [
    paragraph("The integrator and every rule are tested against reference runs computed in Python. The documentation says how."),
    docs,
    paragraph("The two papers behind the site."),
    paperList(),
  ];
}

function describeLinear(data: PlayData, body: HTMLElement): void {
  const model = data.model;
  const equation = formula(
    "\\partial_t y = d\\,\\partial_{\\xi\\xi} y + \\gamma\\,y + b_1(\\xi)\\,u_1(t) + b_2(\\xi)\\,u_2(t)",
    "y_t = d y_ξξ + γ y + b1(ξ) u1(t) + b2(ξ) u2(t)",
    true,
  );

  const rows: Row[] = [
    [
      "Parameters",
      [
        formula(`d = ${model.nu},\\; \\gamma = ${model.gamma}`, `d = ${model.nu}, γ = ${model.gamma}`),
        ". Heat spreads with the coefficient d, and warm parts heat themselves at the rate γ. Left alone, wave shape k grows at the rate ",
        formula("\\gamma - d\\,k^2\\pi^2", "γ - d k² π²"),
        `, which is positive for the first ${growingShapes(model)} shapes.`,
      ],
    ],
    ...settingRows(model, ""),
    timeStepRow(data.step),
    ["No one steers", ["Both pushes are zero."]],
    ["Team", ["A matrix gain: each push is a fixed weighted sum of the coefficients. The two gains minimize the sum of the two bills."]],
    ["Rivals", ["A matrix gain for each player. The two gains are a feedback Nash equilibrium: each is the best answer to the other."]],
    [
      "Blue announces a plan",
      [
        "Blue's push is a function of time that is fixed by the starting shape. Orange's push is its best reply to that schedule, written as a rule: a weighted sum of the coefficients of the rod and of the state of the plan.",
      ],
    ],
    [
      "Blue commits to a rule",
      [
        `A matrix gain for each player. Blue's gain uses the first ${data.leader_modes} wave shapes. It is a local minimizer of Blue's bill averaged over random starts, the one that the search reaches from the rivals' gain. The random starts have independent coefficients with the variance `,
        formula(`(1 + k^2\\pi^2)^{-${data.ensemble_exponent}}`, `(1 + k² π²)^(-${data.ensemble_exponent})`),
        " on shape k. Orange's gain is its best reply to Blue's.",
      ],
    ],
    [
      "Range of validity",
      [
        "The model is linear, so each rule is exact for every state of the reduced model, and no trusted range had to be estimated. The page keeps the rod inside the picture. A start or a bump that would leave the picture is reduced, and a run stops when the rod is far outside it.",
      ],
    ],
  ];

  body.replaceChildren(
    paragraph("The simple rod is a linear reaction-diffusion equation for the temperature y at the place ξ, between 0 and 1, and the time t."),
    equation,
    paragraph("No heat flows through the two ends. Each bill is a cost functional, for player i with the other player j."),
    costFormula(model),
    definitions(rows),
    ...closingNodes(),
  );
}

/** The linear rod with the rules, shapes and settings of its data file. */
export function linearModel(data: PlayData): PlayModel {
  return {
    rod: new LinearRod(data),
    profiles: data.profiles,
    defaultProfile: data.default_profile,
    zones: { leader: data.model.leader_interval, follower: data.model.follower_interval },
    unsteered: {
      gloss: "The rod runs away. This is why control is needed.",
      sentence: "Nobody is steering, so the warm parts of the rod keep getting warmer.",
    },
    planCaption: "Blue's plan is worked out for the starting shape when the run starts. A bump does not change it.",
    // The linear rod has every law for every start, so no reason is ever shown.
    missingLaw: () => "",
    describe: (body) => describeLinear(data, body),
  };
}

/** Fetches a data file of the site. Rejects when it cannot be read. */
export async function fetchData<T>(name: string): Promise<T> {
  const response = await fetch(`./data/${name}`);
  if (!response.ok) throw new Error("data file missing");
  return (await response.json()) as T;
}

/**
 * The rods of the page. The first one is loaded with the page. The data and
 * the code of the cubic rod are fetched only when a visitor chooses it, so
 * that the first view does not wait for them.
 */
export const SOURCES: ModelSource[] = [
  {
    key: "linear",
    label: "Simple rod",
    gloss: "Nothing holds the heat back.",
    load: async () => linearModel(await fetchData<PlayData>("play-linear.json")),
  },
  {
    key: "cubic",
    label: "Rod that fights back",
    gloss: "The further from rest, the harder it pulls back.",
    load: async () => (await import("./cubic-model")).loadCubicModel(),
  },
];
