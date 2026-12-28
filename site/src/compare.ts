// Entry of the Compare page: three charts drawn from one data file, the
// choices that change them, and the sentences generated from the numbers.

import { formatTick } from "./chart-math";
import { Chart, mountChart, playerName } from "./charts";
import {
  allNumbers,
  bumpChart,
  bumpSentence,
  CompareData,
  Expectation,
  EXPECTATIONS,
  expectsChart,
  expectsSentence,
  flatSentence,
  heroChart,
  heroSentence,
  reactionRatio,
  rulesChart,
  SHAPES,
  Start,
  startLabel,
  unsteeredSentence,
} from "./compare-facts";
import { definitions, formula, paragraph, renderWhenOpened } from "./details";
import { setUpLayout } from "./layout";
import { docLink, paperList } from "./links";
import { element, loadData, numbersTable, option } from "./page";

type View = "shape" | "average";

class ComparePage {
  private view: View = "shape";
  private shape: string;
  private expectation: Expectation = "rough";
  private readonly hero: Chart;
  private readonly rules: Chart;
  private readonly expects: Chart;
  private readonly bump: Chart;

  constructor(private readonly data: CompareData) {
    this.shape = data.default_profile;
    // The page is shown first, so that each chart is drawn at the width it has on the page.
    element("content").hidden = false;
    this.buildOptions();
    this.hero = mountChart(element("hero-chart"), heroChart(data, this.start), { name: "Both bills under each set of rules" });
    this.rules = mountChart(element("rules-chart"), rulesChart(data, this.expectation), { name: "Blue's two rules as curves along the rod" });
    this.expects = mountChart(element("expects-chart"), expectsChart(data, this.expectation), { name: "How the chosen rule does on each kind of start" });
    this.bump = mountChart(element("bump-chart"), bumpChart(data, this.start), { name: "Both bills with one bump" });
    element("rules-sentence").textContent = `At its strongest, the rule for smooth starts reacts ${formatTick(Number(reactionRatio(data).toPrecision(2)))} times as strongly as the rule for rough starts.`;
    element("expects-table").replaceChildren(this.expectsTable());
    element("flat-sentence").textContent = flatSentence(data);
    this.describe(element("details-body"));
    renderWhenOpened(element<HTMLDetailsElement>("details"));
    this.showBills();
    this.showExpectation();
  }

  private get start(): Start {
    return this.view === "average" ? "average" : this.shape;
  }

  private buildOptions(): void {
    const views = element("view-options");
    views.append(
      option("view", "shape", "This starting shape", true, () => this.chooseView("shape")),
      option("view", "average", "Average over many shapes", false, () => this.chooseView("average")),
    );
    const shapes = element("shape-options");
    for (const shape of SHAPES) {
      shapes.append(option("shape", shape.key, shape.label, shape.key === this.shape, () => this.chooseShape(shape.key)));
    }
    const expectations = element("expectation-options");
    for (const entry of EXPECTATIONS) {
      expectations.append(option("expectation", entry.key, entry.label, entry.key === this.expectation, () => this.chooseExpectation(entry.key)));
    }
  }

  private chooseView(view: View): void {
    this.view = view;
    // The starting shape plays no part in an average.
    for (const input of element("shape-options").querySelectorAll("input")) input.disabled = view === "average";
    this.showBills();
  }

  private chooseShape(shape: string): void {
    this.shape = shape;
    this.showBills();
  }

  private chooseExpectation(expectation: Expectation): void {
    this.expectation = expectation;
    this.showExpectation();
  }

  private showBills(): void {
    const start = this.start;
    const from = start === "average" ? "averaged over many rough starting shapes" : `from ${startLabel(start)}`;
    element("hero-caption").textContent = `Blue's bill and Orange's bill under each set of rules, ${from}.`;
    this.hero.update(heroChart(this.data, start));
    element("hero-sentence").textContent = heroSentence(this.data, start);
    element("hero-note").textContent = unsteeredSentence(this.data, start);
    element("bump-caption").textContent = `Both bills with the bump, ${from}.`;
    this.bump.update(bumpChart(this.data, start));
    element("bump-sentence").textContent = bumpSentence(this.data, start);
  }

  private showExpectation(): void {
    this.rules.update(rulesChart(this.data, this.expectation));
    this.expects.update(expectsChart(this.data, this.expectation));
    element("expects-caption").textContent = `Average bills under the rule made for ${this.expectation} starts, and as rivals, on each kind of start.`;
    element("expects-sentence").textContent = expectsSentence(this.data, this.expectation);
  }

  /** Both rules and the rivals on both kinds of start, with all four averages of each. */
  private expectsTable(): HTMLElement {
    const average = this.data.expects.average;
    const cell = (value: number) => value.toFixed(2);
    const head = (who: "blue" | "orange", starts: string) => {
      const holder = document.createElement("span");
      // The comma stays on the line of the name when the cell is narrow.
      const name = document.createElement("span");
      name.className = "together";
      name.append(playerName(who), ",");
      holder.append(name, ` ${starts} starts`);
      return holder;
    };
    const rows = (["smooth", "rough", "rivals"] as const).map((rule) => [
      rule === "rivals" ? "Rivals" : `Rule for ${rule} starts`,
      cell(average[rule].smooth[0]),
      cell(average[rule].smooth[1]),
      cell(average[rule].rough[0]),
      cell(average[rule].rough[1]),
    ]);
    return numbersTable(
      "average bills of both rules on both kinds of start",
      ["Blue's rule", head("blue", "smooth"), head("orange", "smooth"), head("blue", "rough"), head("orange", "rough")],
      rows,
      "Average bills of both rules on both kinds of start. Lower is better.",
    );
  }

  private describe(body: HTMLElement): void {
    const data = this.data;
    const variance = (s: number) => formula(`(1 + k^2\\pi^2)^{-${s}}`, `(1 + k² π²)^(-${s})`);
    const schedules = data.bump.schedules;
    const numbers = allNumbers(data);
    body.replaceChildren(
      paragraph(
        `The page uses the simple rod of the Play page with ${data.modes} wave shapes and the same five sets of rules. Blue's rule uses the first ${data.leader_modes} wave shapes.`,
      ),
      definitions([
        [
          "Random starts",
          [
            "The coefficient of a random start on wave shape k has mean zero and is independent of the others. For rough starts its variance is ",
            variance(data.ensemble_exponents.rough),
            " and for smooth starts it is ",
            variance(data.ensemble_exponents.smooth),
            ". The averages of the first and the third chart are over rough starts, as on the Play page. The sentence under the table of the second part uses starts with the variance 1 on every wave shape, for which no rule was computed.",
          ],
        ],
        [
          "Averages",
          [
            "A bill under a fixed set of rules is a quadratic function of the start, so its average over the random starts is the trace of a cost matrix against their covariance. The averages are exact. No starting shapes are sampled, so there is no sampling error and no interval to report.",
          ],
        ],
        [
          "Blue's two rules",
          [
            "Each rule is a local minimizer of Blue's average bill over one kind of start, the one that the search reaches from what Blue does as a rival. Orange's rule is its best reply to Blue's.",
          ],
        ],
        [
          "The bump",
          [
            `A Gaussian profile centered at ${data.bump.center} with standard deviation ${data.bump.standard_deviation} is added to the temperature at time ${data.bump.time}. Its size is ${data.bump.size_over_norm_of_start} times the size of the start, both measured in the mean-square sense. In the average, the cross term between the bump and the start vanishes.`,
          ],
        ],
        [
          "The plan",
          [
            "Blue's plan is a function of time worked out for the starting shape. Orange's reply is used in feedback form, so Orange reacts to the bump and Blue does not. " +
              `If Orange also followed a schedule fixed in advance, nobody would react. A part of the bump, ${formatTick(Number(schedules.bump_on_growing_modes.toPrecision(2)))} of its size, lies on the ${schedules.growing_modes} wave shapes that grow by themselves, so the rod would run away and both bills would be unbounded.`,
          ],
        ],
        [
          "No one steers",
          [
            `${schedules.growing_modes} wave shapes grow by themselves. A start or a bump with a part on them has no finite bill. A start without such a part dies away, and its bills are finite.`,
          ],
        ],
      ]),
      paragraph("All numbers of the page, to five digits."),
      numbersTable("all numbers of the page", numbers.head, numbers.rows),
      paragraph("More on the rules and on how the numbers are computed."),
      (() => {
        const list = document.createElement("ul");
        for (const link of [docLink("solution-concepts"), docLink("linear-quadratic"), docLink("site")]) {
          const item = document.createElement("li");
          item.append(link);
          list.append(item);
        }
        return list;
      })(),
      paragraph("The two papers behind the site."),
      paperList(),
    );
  }
}

setUpLayout("compare");
loadData<CompareData>("compare.json", (data) => new ComparePage(data));
