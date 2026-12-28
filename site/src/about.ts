// Entry of the About page: the shared layout, the numbers read from the
// data file, and the diagram with its explanations.

import { AboutData, AboutSummary, summarize } from "./about-facts";
import { buildDiagram } from "./diagram";
import { DocName, docLink } from "./links";
import { setUpLayout, settleTourInvitation } from "./layout";

function element<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

/** A bill as the page prints it. */
function bill(value: number): string {
  return value.toFixed(2);
}

/** A relative change in words, such as "0.6 percent less". */
function change(share: number): string {
  return `${(Math.abs(share) * 100).toFixed(1)} percent ${share < 0 ? "less" : "more"}`;
}

function fill(name: string, text: string): void {
  const holder = document.querySelector<HTMLElement>(`[data-fill="${name}"]`);
  if (holder) holder.textContent = text;
}

function showNumbers(s: AboutSummary): void {
  element("n-blue-rivals").textContent = bill(s.rivals[0]);
  element("n-blue-committed").textContent = bill(s.committed[0]);
  element("n-blue-change").textContent = change(s.blueChange);
  element("n-orange-rivals").textContent = bill(s.rivals[1]);
  element("n-orange-committed").textContent = bill(s.committed[1]);
  element("n-orange-change").textContent = change(s.orangeChange);
  element("numbers").hidden = false;

  fill("team", `On average the two bills add up to ${bill(s.rivals[0] + s.rivals[1])} as rivals and to ${bill(s.team[0] + s.team[1])} as a team.`);
  fill("change", `On average Blue pays ${change(s.blueChange)} and Orange pays ${change(s.orangeChange)}.`);
  fill(
    "shapes",
    `From One hump, Blue pays ${bill(s.oneHump.committed[0])} under its rule and ${bill(s.oneHump.rivals[0])} as a rival, and Orange pays ${bill(s.oneHump.committed[1])} and ${bill(s.oneHump.rivals[1])}. ` +
      `From Two humps, Blue pays ${bill(s.twoHumps.committed[0])} under its rule and ${bill(s.twoHumps.rivals[0])} as a rival, and Orange pays ${bill(s.twoHumps.committed[1])} and ${bill(s.twoHumps.rivals[1])}.`,
  );
  fill(
    "best",
    `Under the best one found, Blue pays ${bill(s.best.blue)} on average where it pays ${bill(s.rivals[0])} as a rival, and Orange pays ${bill(s.best.orange)} where it pays ${bill(s.rivals[1])}.`,
  );
}

// ---------------------------------------------------------------- the diagram
interface Explanation {
  label: string;
  text: (modes: number | null) => string;
  links: { doc: DocName; text: string }[];
}

const EXPLANATIONS: Explanation[] = [
  {
    label: "The equation of the rod",
    text: () =>
      "One equation says how the temperature changes at each place along the rod. Heat spreads, warm parts heat themselves, and each controller adds or removes heat on its own stretch.",
    links: [{ doc: "setting", text: "The setting, with the equation and its numbers" }],
  },
  {
    label: "A few wave shapes",
    text: (modes) =>
      `The temperature along the rod is written as a sum of ${modes ?? "a few"} wave shapes, from flat to finely rippled. The page then only has to follow how much of each shape is present.`,
    links: [
      { doc: "setting", text: "The setting, with the reduced model" },
      { doc: "site", text: "What this site computes" },
    ],
  },
  {
    label: "The rules",
    text: () =>
      "A rule turns the state of the rod into a push, one for Blue and one for Orange. The rules are computed in advance, one set for each game, and the page reads them from a small file.",
    links: [
      { doc: "solution-concepts", text: "The solution concepts behind the five games" },
      { doc: "linear-quadratic", text: "How the rules are computed" },
    ],
  },
  {
    label: "The bills",
    text: () =>
      "A bill adds up over time how far the rod is from where a player wants it and how hard that player pushes. The page adds up both bills while the rod runs, so you can see who pays what.",
    links: [{ doc: "evaluation", text: "How results are evaluated" }],
  },
];

let modes: number | null = null;
let openBox: number | null = null;

function showExplanation(index: number | null): void {
  openBox = index;
  const panel = element("how-panel");
  if (index === null) {
    panel.replaceChildren();
    panel.hidden = true;
    return;
  }
  const explanation = EXPLANATIONS[index];
  const title = document.createElement("h3");
  title.textContent = explanation.label;
  const text = document.createElement("p");
  text.textContent = explanation.text(modes);
  const links = document.createElement("p");
  links.className = "how-links";
  explanation.links.forEach((entry) => links.append(docLink(entry.doc, entry.text)));
  panel.replaceChildren(title, text, links);
  panel.hidden = false;
}

// ---------------------------------------------------------------- loading
async function load(): Promise<void> {
  const error = element("load-error");
  let data: AboutData;
  try {
    const response = await fetch("./data/about.json");
    if (!response.ok) throw new Error("data file missing");
    data = (await response.json()) as AboutData;
  } catch {
    error.hidden = false;
    return;
  }
  error.hidden = true;
  modes = data.modes;
  showNumbers(summarize(data));
  showExplanation(openBox);
}

setUpLayout("about");
buildDiagram(
  element("how-diagram"),
  EXPLANATIONS.map((explanation) => explanation.label),
  "how-panel",
  showExplanation,
);
element("about-tour").addEventListener("click", () => settleTourInvitation());
element("retry").addEventListener("click", () => void load());
void load();
