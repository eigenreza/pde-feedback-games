// The findings of the Results page as its data file holds them, and the
// headings under which the page shows them.

import { capitalize, ChartSpec } from "./chart-math";

export type Status = "proved" | "observed" | "conjectured";
export type PaperKey = "nash" | "commit";

export interface Finding {
  name: string;
  status: Status;
  /** The statement, as the project's own summary gives it. */
  text: string;
  /** What is plotted, one sentence on what to look at, and the chart; all three or none. */
  caption?: string;
  look?: string;
  chart?: ChartSpec;
}

export interface PaperFindings {
  key: PaperKey;
  findings: Finding[];
  /** Settings of the computed numbers, where the paper has one common setting. */
  modes?: number;
  leader_modes?: number;
}

export interface ResultsData {
  papers: PaperFindings[];
}

/** A short heading for each finding. It names the subject and states no number. */
const TITLES: Record<string, string> = {
  solvability: "When the expansion can be computed",
  singular: "Where the expansion fails",
  ratio: "The condition holds for the rod",
  truncation: "How little a player gains by deviating",
  orders: "The predicted powers are observed",
  convergence: "The expansion converges near rest",
  refinement: "The guaranteed radius shrinks as modes are added",
  several: "Several equilibria, and one where the condition fails",
  "open-loop": "Schedules and rules give different equilibria",
  "one-state": "With one state, the rule that is best for the leader pushes away from rest",
  existence: "When a best rule exists",
  "no-price": "What the leader saves and what the follower pays",
  withdrawal: "Under the best rule found, more of the stabilizing falls to the follower",
  price: "With a price on the follower's effort",
  schedules: "A schedule cannot react to a bump",
  bump: "A bump of another shape can undo the advantage",
};

/** The heading of a finding. A finding without one is headed by its own name. */
export function findingTitle(name: string): string {
  return TITLES[name] ?? capitalize(name.replaceAll("-", " "));
}

/** The statement as a sentence of the page. */
export function findingText(finding: Finding): string {
  return capitalize(finding.text);
}

/** The setting of the computed numbers of a paper, when it has one. */
export function settingNote(paper: PaperFindings): string | null {
  if (paper.modes === undefined || paper.leader_modes === undefined) return null;
  return `The observed numbers in this part are for ${paper.modes} modes, equal effort prices and smooth random starts, with a leader's rule that uses the first ${paper.leader_modes} modes.`;
}

/** What must hold for the page to show the file as it is. */
export function resultsFacts(data: ResultsData): Record<string, boolean> {
  const all = data.papers.flatMap((paper) => paper.findings);
  const charts = all.filter((finding) => finding.chart !== undefined);
  const numbers = charts.flatMap((finding) => {
    const chart = finding.chart!;
    if (chart.kind === "bars") return chart.groups.flatMap((group) => group.bars.map((bar) => bar.value)).filter((value): value is number => value !== null);
    return chart.series.flatMap((series) => series.points.flat());
  });
  return {
    "the findings come under the two papers, in their order": data.papers.map((paper) => paper.key).join() === "nash,commit",
    "every paper has findings": data.papers.every((paper) => paper.findings.length > 0),
    "every status is one of the three words": all.every((finding) => ["proved", "observed", "conjectured"].includes(finding.status)),
    "every finding has a heading of its own": all.every((finding) => finding.name in TITLES),
    "a chart comes with its caption and its sentence": all.every((finding) => (finding.chart === undefined) === (finding.look === undefined) && (finding.chart === undefined) === (finding.caption === undefined)),
    "every number of a chart is a finite number": numbers.every((value) => Number.isFinite(value)),
    "a bar without a number says why": charts.every((finding) => finding.chart!.kind !== "bars" || finding.chart!.groups.every((group) => group.bars.every((bar) => bar.value !== null || Boolean(bar.note)))),
    "values on a logarithmic axis are positive": charts.every((finding) => {
      const chart = finding.chart!;
      if (chart.kind !== "lines") return true;
      return chart.series.every((series) => series.points.every((point) => (!chart.x.log || point[0] > 0) && (!chart.y.log || point[1] > 0)));
    }),
  };
}
