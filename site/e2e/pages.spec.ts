// The pages Compare, How it is computed and Results on the production
// build: what a visitor sees there, against the data files of the site.
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Page } from "@playwright/test";
import { formatNumber } from "../src/chart-math";
import { choose, expect, test } from "./helpers";

const REPOSITORY = "https://github.com/eigenreza/pde-feedback-games";
const RULES = ["No one steers", "Team", "Rivals", "Blue announces a plan", "Blue commits to a rule"];

async function data(page: Page, name: string) {
  return (await page.request.get(`./data/${name}`)).json();
}

/** The text that a chart shows, in the order in which it is drawn. */
async function chartText(page: Page, holder: string): Promise<string> {
  return (await page.locator(`${holder} svg.chart text`).allTextContents()).join(" | ");
}

test.describe("The header", () => {
  test("has the five pages in order on every page, and marks the current one", async ({ page }) => {
    const pages = [
      ["Play", "./"],
      ["Compare", "./compare.html"],
      ["How it is computed", "./how-it-is-computed.html"],
      ["Results", "./results.html"],
      ["About", "./about.html"],
    ];
    for (const [label, address] of pages) {
      await page.goto(address);
      const links = page.locator("#site-header nav a");
      await expect(links).toHaveText(pages.map((entry) => entry[0]));
      await expect(page.locator('#site-header nav a[aria-current="page"]')).toHaveText(label);
      await expect(page.locator("#tour-start")).toBeVisible();
      await expect(page.locator("#theme-toggle")).toBeVisible();
      await expect(page.locator("#repository-link")).toHaveAttribute("href", REPOSITORY);
      await expect(page.locator("#site-footer")).toContainText("Developed by Reza Azad Gholami");
      // Every link of the header is large enough for a thumb.
      for (const box of await links.evaluateAll((nodes) => nodes.map((node) => node.getBoundingClientRect().height))) {
        expect(box).toBeGreaterThanOrEqual(44);
      }
    }
  });

  test("leads from page to page", async ({ page }) => {
    await page.goto("./");
    await page.locator("#nav-compare").click();
    await expect(page).toHaveURL(/compare\.html$/);
    await page.locator("#nav-method").click();
    await expect(page).toHaveURL(/how-it-is-computed\.html$/);
    await page.locator("#nav-results").click();
    await expect(page).toHaveURL(/results\.html$/);
    await page.locator("#nav-play").click();
    await expect(page.locator("#rod")).toBeVisible();
  });

  test("the tour control of the new pages leads to the tour on the Play page", async ({ page }) => {
    for (const address of ["./compare.html", "./how-it-is-computed.html", "./results.html"]) {
      await page.goto(address);
      await page.locator("#tour-start").click();
      await expect(page.locator("#tour-card")).toBeVisible();
      await expect(page.locator("#tour-count")).toHaveText("Tour, step 1 of 6");
    }
  });
});

test.describe("Compare", () => {
  test("shows both bills under the five sets of rules, with labels, for the default starting shape", async ({ page }) => {
    await page.goto("./");
    await page.locator("#nav-compare").click();
    await expect(page.locator("h1")).toHaveText("The same start, five sets of rules. Who pays what?");
    await expect(page.locator(".how-to")).toHaveText("Choose a starting shape, or let the site average over many.");
    const compare = await data(page, "compare.json");
    await expect(page.locator("#hero-chart svg.chart")).toBeVisible();
    await expect(page.locator(`#shape-${compare.default_profile}`)).toBeChecked();
    await expect(page.locator("#view-shape")).toBeChecked();

    const shown = await chartText(page, "#hero-chart");
    for (const rule of RULES) expect(shown).toContain(rule);
    expect(shown.match(/Blue/g)!.length).toBeGreaterThanOrEqual(5);
    expect(shown.match(/Orange/g)).toHaveLength(5);
    // Without control there is no bill, and the chart says so in words.
    expect(shown.match(/runs away/g)).toHaveLength(2);
    const bills = compare.bills.shapes[compare.default_profile];
    for (const rule of ["team", "rivals", "plan", "committed"]) {
      for (const value of bills[rule]) expect(shown).toContain(formatNumber(value));
    }
    // Blue's bars are marked with squares and Orange's with circles.
    await expect(page.locator("#hero-chart svg.chart rect.mark.blue")).toHaveCount(5);
    await expect(page.locator("#hero-chart svg.chart circle.mark.orange")).toHaveCount(5);
    await expect(page.locator("#hero-chart svg.chart rect.bar")).toHaveCount(8);
    await expect(page.locator("#hero-sentence")).toContainText("by committing to a rule Blue pays");
    await expect(page.locator("#hero-sentence")).toContainText("Orange pays");
  });

  test("the switch to the average changes the chart and the sentence", async ({ page }) => {
    await page.goto("./compare.html");
    const compare = await data(page, "compare.json");
    await expect(page.locator("#hero-chart svg.chart")).toBeVisible();
    const before = await chartText(page, "#hero-chart");
    const bumpBefore = await chartText(page, "#bump-chart");
    await choose(page, "Average over many shapes");
    await expect(page.locator("#view-average")).toBeChecked();
    const after = await chartText(page, "#hero-chart");
    expect(after).not.toBe(before);
    expect(await chartText(page, "#bump-chart")).not.toBe(bumpBefore);
    for (const rule of ["team", "rivals", "plan", "committed"]) {
      for (const value of compare.bills.average[rule]) expect(after).toContain(formatNumber(value));
    }
    const { rivals, committed } = compare.bills.average;
    const blue = ((100 * (rivals[0] - committed[0])) / rivals[0]).toFixed(1);
    const orange = ((100 * (committed[1] - rivals[1])) / rivals[1]).toFixed(1);
    await expect(page.locator("#hero-sentence")).toHaveText(
      `By committing to a rule, Blue pays ${blue} percent less than as a rival, on average, and Orange pays ${orange} percent more than as a rival.`,
    );
    // A starting shape plays no part in an average.
    for (const input of await page.locator("#shape-options input").all()) await expect(input).toBeDisabled();
    await choose(page, "This starting shape");
    expect(await chartText(page, "#hero-chart")).toBe(before);
    await choose(page, "Ripple");
    await expect(page.locator("#hero-note")).toContainText("dies away by itself");
    expect((await chartText(page, "#hero-chart")).match(/runs away/g)).toBeNull();
  });

  test("draws Blue's two rules for smooth and for rough starts, and switches between them", async ({ page }) => {
    await page.goto("./compare.html");
    const compare = await data(page, "compare.json");
    const curves = page.locator("#rules-chart svg.chart path.line");
    await expect(curves).toHaveCount(2);
    await expect(page.locator("#rules-chart .legend li")).toHaveText(["Rule for smooth starts", "Rule for rough starts"]);
    await expect(page.locator("#expectation-rough")).toBeChecked();
    // The chosen rule is the solid curve.
    await expect(page.locator("#rules-chart svg.chart path.line.dash")).toHaveCount(1);
    const dashed = () => curves.evaluateAll((nodes) => nodes.map((node) => node.classList.contains("dash")));
    expect(await dashed()).toEqual([true, false]);
    const rough = await page.locator("#expects-sentence").textContent();
    expect(rough).toContain("With the rule made for rough starts");
    const bars = await chartText(page, "#expects-chart");

    await choose(page, "Blue expects smooth starts");
    expect(await dashed()).toEqual([false, true]);
    await expect(page.locator("#expects-sentence")).toContainText("With the rule made for smooth starts");
    const smoothBars = await chartText(page, "#expects-chart");
    expect(smoothBars).not.toBe(bars);
    for (const starts of ["smooth", "rough"]) {
      for (const value of compare.expects.average.smooth[starts]) expect(smoothBars).toContain(formatNumber(value));
    }
    await expect(page.locator("main")).toContainText("The rule to promise depends on what Blue expects to face.");
    for (const key of ["smooth", "rough", "rivals"]) {
      for (const value of compare.expects.flat.average[key]) await expect(page.locator("#flat-sentence")).toContainText(formatNumber(value));
    }
    // The table has both rules and the rivals on both kinds of start.
    const rows = page.locator("#expects-table tbody tr");
    await expect(rows).toHaveCount(3);
    await expect(rows.nth(0)).toContainText(compare.expects.average.smooth.rough[0].toFixed(2));
    await expect(rows.nth(2)).toContainText(compare.expects.average.rivals.smooth[1].toFixed(2));
  });

  test("shows the bills after a bump, with the bills without it marked", async ({ page }) => {
    await page.goto("./compare.html");
    const compare = await data(page, "compare.json");
    await expect(page.locator("#bump-chart svg.chart")).toBeVisible();
    await expect(page.locator("#bump-chart svg.chart line.bar-mark")).toHaveCount(8);
    const shown = await chartText(page, "#bump-chart");
    for (const rule of RULES) expect(shown).toContain(rule);
    expect(shown.match(/runs away/g)).toHaveLength(2);
    const plan = compare.bump.shapes[compare.default_profile].plan;
    for (const value of plan.with) expect(shown).toContain(formatNumber(value));
    await expect(page.locator("#bump-sentence")).toContainText(`from ${formatNumber(plan.without[1])} to ${formatNumber(plan.with[1])} under the plan`);
    await expect(page.locator("main")).toContainText("Under the plan, Blue keeps to its schedule and Orange reacts to what the rod does.");
  });

  test("works with the keyboard, and gives every chart as text and as a table", async ({ page }) => {
    await page.goto("./compare.html");
    await expect(page.locator("#hero-chart svg.chart")).toBeVisible();
    await page.locator("#view-shape").focus();
    await page.keyboard.press("ArrowRight");
    await expect(page.locator("#view-average")).toBeChecked();
    await expect(page.locator("#hero-caption")).toContainText("averaged over many rough starting shapes");

    const expander = page.locator("#hero-chart details.chart-details");
    await expander.locator("summary").focus();
    await page.keyboard.press("Enter");
    await expect(expander.locator(".chart-words")).toContainText("No one steers: runs away.");
    await expect(expander.locator(".chart-words")).toContainText("Blue announces a plan: Blue ");
    await expect(expander.locator("tbody tr")).toHaveCount(5);
    // The picture is named, and described by the text.
    const picture = page.locator("#hero-chart svg.chart");
    await expect(picture).toHaveAttribute("role", "img");
    await expect(picture).toHaveAttribute("aria-label", "Both bills under each set of rules");
    const described = await picture.getAttribute("aria-describedby");
    await expect(page.locator(`#${described}`)).toContainText("Rivals: Blue ");
  });

  test("Details gives the starts in exact terms, what happens under two schedules, and all numbers", async ({ page }) => {
    await page.goto("./compare.html");
    const compare = await data(page, "compare.json");
    await page.locator("#details > summary").click();
    await expect(page.locator("#details .katex").first()).toBeVisible();
    await expect(page.locator("#details")).toContainText("No starting shapes are sampled, so there is no sampling error and no interval to report.");
    await expect(page.locator("#details")).toContainText("the rod would run away and both bills would be unbounded");
    await expect(page.locator("#details")).toContainText(`added to the temperature at time ${compare.bump.time}`);
    await expect(page.locator("#details .numbers tbody tr")).toHaveCount(25);
    await expect(page.locator('#details a[href$="/docs/solution-concepts.md"]')).toBeVisible();
    await expect(page.locator('#details a[href$="/paper/committed-feedback.pdf"]')).toBeVisible();
  });

  test("if the numbers cannot be loaded, one line with Retry appears and Retry works", async ({ page, watch }) => {
    watch.allowConsoleErrors = true;
    await page.route("**/data/compare.json", (route) => route.abort());
    await page.goto("./compare.html");
    await expect(page.locator("#load-error")).toBeVisible();
    await expect(page.locator("#load-error")).toContainText("The numbers on this page could not be loaded.");
    await expect(page.locator("#nav-about")).toBeVisible();
    await expect(page.locator("#content")).toBeHidden();
    await page.unroute("**/data/compare.json");
    await page.locator("#retry").click();
    await expect(page.locator("#load-error")).toBeHidden();
    await expect(page.locator("#hero-chart svg.chart")).toBeVisible();
  });
});

test.describe("How it is computed", () => {
  test("the loop can be scrubbed with the slider", async ({ page }) => {
    await page.goto("./");
    await page.locator("#nav-method").click();
    await expect(page.locator("h1")).toHaveText("Blue's rule is found by a loop: propose a rule, let Orange find its best reply, read Blue's bill, improve.");
    await expect(page.locator(".how-to")).toHaveText("Press Play to watch the loop run, or drag the slider.");
    const method = await data(page, "method.json");
    const steps = method.descent.steps;
    const last = steps.length - 1;
    await expect(page.locator("#loop li")).toHaveText(["Blue proposes a rule", "Orange finds its best reply", "Both bills are computed", "Blue improves the rule"]);
    await expect(page.locator("#loop-count")).toHaveText(`Step 0 of ${last}`);
    await expect(page.locator("#bill-chart svg.chart rect.mark.blue")).toHaveCount(steps.length);
    await expect(page.locator("#bill-chart svg.chart circle.ring")).toHaveCount(1);
    await expect(page.locator("#rule-chart svg.chart path.line")).toHaveCount(2);

    const curve = () => page.locator("#rule-chart svg.chart path.line").first().getAttribute("d");
    const ring = () => page.locator("#bill-chart svg.chart circle.ring").getAttribute("cx");
    const firstCurve = await curve();
    const firstRing = await ring();
    const slider = page.locator("#loop-step");
    await slider.focus();
    for (let step = 1; step <= 3; step++) await page.keyboard.press("ArrowRight");
    await expect(page.locator("#loop-count")).toHaveText(`Step 3 of ${last}`);
    await expect(slider).toHaveAttribute("aria-valuetext", `Step 3 of ${last}`);
    await expect(page.locator("#loop-sentence")).toHaveText(
      `Step 3 of ${last}. Blue's average bill is ${steps[3].blue.toFixed(4)} and Orange's is ${steps[3].orange.toFixed(4)}. As rivals they pay ${method.descent.rivals[0].toFixed(4)} and ${method.descent.rivals[1].toFixed(4)}.`,
    );
    expect(await curve()).not.toBe(firstCurve);
    expect(await ring()).not.toBe(firstRing);
    await page.keyboard.press("Home");
    await expect(page.locator("#loop-count")).toHaveText(`Step 0 of ${last}`);
    expect(await curve()).toBe(firstCurve);
    await page.keyboard.press("End");
    await expect(page.locator("#loop-count")).toHaveText(`Step ${last} of ${last}`);
    await expect(page.locator("#loop-sentence")).toContainText(steps[last].blue.toFixed(4));
  });

  test("the loop plays to its end, lights its boxes in turn, and can be paused", async ({ page }) => {
    await page.goto("./how-it-is-computed.html");
    const method = await data(page, "method.json");
    const last = method.descent.steps.length - 1;
    const play = page.locator("#loop-play");
    await expect(play).toHaveText("Play");
    await expect(page.locator("#loop li.lit")).toHaveCount(0);
    // The page itself records which boxes are lit, in order, so that the test does not depend on when it looks.
    await page.evaluate(() => {
      const boxes = Array.from(document.querySelectorAll("#loop li"));
      const lit: number[] = [];
      (window as unknown as { litBoxes: number[] }).litBoxes = lit;
      new MutationObserver(() => {
        const index = boxes.findIndex((box) => box.classList.contains("lit"));
        if (index >= 0 && lit[lit.length - 1] !== index) lit.push(index);
      }).observe(document.getElementById("loop")!, { subtree: true, attributes: true, attributeFilter: ["class"] });
    });
    const litBoxes = () => page.evaluate(() => (window as unknown as { litBoxes: number[] }).litBoxes);
    await play.click();
    await expect(play).toHaveText("Pause");
    await expect(page.locator("#loop li.lit")).toHaveCount(1);
    await expect(page.locator('#loop li[aria-current="step"]')).toHaveCount(1);
    await expect(page.locator("#loop-count")).not.toHaveText(`Step 0 of ${last}`, { timeout: 30_000 });
    // In one pass through the loop the four boxes were lit in turn.
    expect((await litBoxes()).slice(0, 5)).toEqual([0, 1, 2, 3, 0]);
    await play.click();
    await expect(play).toHaveText("Play");
    await expect(page.locator("#loop li.lit")).toHaveCount(0);
    const paused = await page.locator("#loop-count").textContent();
    await page.waitForTimeout(700);
    await expect(page.locator("#loop-count")).toHaveText(paused!);

    await play.click();
    await expect(page.locator("#loop-count")).toHaveText(`Step ${last} of ${last}`, { timeout: 80_000 });
    // At the end the loop stops by itself, after the bills of the last step.
    await expect(play).toHaveText("Play", { timeout: 30_000 });
    await expect(page.locator("#loop li.lit")).toHaveCount(0);
    expect((await litBoxes()).slice(-3)).toEqual([0, 1, 2]);
    await expect(page.locator("#loop-step")).toHaveValue(String(last));
    // Play at the end starts over.
    await play.click();
    await expect(page.locator("#loop-count")).toHaveText(`Step 0 of ${last}`);
    await play.click();
  });

  test("the curves of both rules follow the number of wave shapes", async ({ page }) => {
    await page.goto("./how-it-is-computed.html");
    const method = await data(page, "method.json");
    const sizes = method.refinement.map((row: { modes: number }) => row.modes);
    expect(sizes).toEqual([4, 8, 16, 32, 64]);
    await expect(page.locator("#modes-count")).toHaveText(`${method.descent.modes} wave shapes`);
    await expect(page.locator("#modes-chart svg.chart path.line.blue")).toHaveCount(1);
    await expect(page.locator("#modes-chart svg.chart path.line.orange")).toHaveCount(1);
    await expect(page.locator("#modes-chart .legend li")).toHaveText(["Blue's rule", "Orange's rule"]);
    const orange = () => page.locator("#modes-chart svg.chart path.line.orange").getAttribute("d");
    const slider = page.locator("#modes");
    await slider.focus();
    await page.keyboard.press("Home");
    await expect(page.locator("#modes-count")).toHaveText("4 wave shapes");
    await expect(page.locator("#modes-sentence")).toContainText("at its coarsest");
    const coarse = await orange();
    await page.keyboard.press("ArrowRight");
    await expect(page.locator("#modes-count")).toHaveText("8 wave shapes");
    await expect(page.locator("#modes-sentence")).toContainText("From 4 to 8 wave shapes, Blue's curve moves by");
    expect(await orange()).not.toBe(coarse);
    await page.keyboard.press("End");
    await expect(page.locator("#modes-count")).toHaveText("64 wave shapes");
    await expect(slider).toHaveAttribute("aria-valuetext", "64 wave shapes");
    await expect(page.locator("#modes-sentence")).toContainText("From 32 to 64 wave shapes");
  });

  test("the surface is drawn with its measured bills, and the three tiles show their check marks", async ({ page }) => {
    await page.goto("./how-it-is-computed.html");
    const method = await data(page, "method.json");
    await expect(page.locator("#surface svg")).toBeVisible();
    await expect(page.locator("#surface svg circle.surface-dot")).toHaveCount(method.slice.points.length);
    await expect(page.locator("main")).toContainText(
      "The rule comes from a surface that says how expensive each state of the rod will be. The dots are bills measured by running the rod from those states.",
    );
    // Outside Details, where the page says that the surface is not fitted, the word does not occur.
    const outside = await page.locator("main").evaluate((main) => {
      const copy = main.cloneNode(true) as HTMLElement;
      copy.querySelector("#details")?.remove();
      return copy.textContent ?? "";
    });
    expect(outside).not.toContain("fitted");
    await expect(page.locator("#surface-sentence")).toContainText(`polynomial of degree ${method.slice.degree}`);
    await page.locator("#surface-details > summary").click();
    await expect(page.locator("#surface-table tbody tr")).toHaveCount(method.slice.points.length);

    const tiles = page.locator("#tiles .tile");
    await expect(tiles).toHaveCount(3);
    await expect(tiles.locator("h3")).toHaveText(["Passed: One controller", "Passed: Team", "Passed: Pure opponents"]);
    for (const [index, key] of ["one_controller", "team", "opponents"].entries()) {
      await expect(tiles.nth(index).locator(".check-mark svg")).toBeVisible();
      const check = method.checks[key];
      expect(check.passed).toBe(true);
      await expect(tiles.nth(index)).toContainText(`The loop reproduces the rule to ${check.rule_digits} digits and Blue's bill to ${check.bill_digits} digits.`);
    }

    await page.locator("#details > summary").click();
    await expect(page.locator("#details .katex").first()).toBeVisible();
    await expect(page.locator("#details")).toContainText("They are not fitted to data.");
    await expect(page.locator("#details .numbers tbody tr")).toHaveCount(3);
    await expect(page.locator('#details a[href$="/docs/linear-quadratic.md"]')).toBeVisible();
    await expect(page.locator('#details a[href$="/paper/feedback-nash.pdf"]')).toBeVisible();
  });

  test("if the numbers cannot be loaded, one line with Retry appears and Retry works", async ({ page, watch }) => {
    watch.allowConsoleErrors = true;
    await page.route("**/data/method.json", (route) => route.abort());
    await page.goto("./how-it-is-computed.html");
    await expect(page.locator("#load-error")).toBeVisible();
    await expect(page.locator("#nav-play")).toBeVisible();
    await page.unroute("**/data/method.json");
    await page.locator("#retry").click();
    await expect(page.locator("#load-error")).toBeHidden();
    await expect(page.locator("#tiles .tile")).toHaveCount(3);
  });
});

test.describe("How it is computed with reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });

  test("nothing moves until Play is pressed, and then the loop still reaches its end", async ({ page }) => {
    await page.goto("./how-it-is-computed.html");
    const method = await data(page, "method.json");
    const last = method.descent.steps.length - 1;
    await expect(page.locator("#loop-count")).toHaveText(`Step 0 of ${last}`);
    await page.waitForTimeout(600);
    await expect(page.locator("#loop-count")).toHaveText(`Step 0 of ${last}`);
    await expect(page.locator("#loop li.lit")).toHaveCount(0);
    await page.locator("#loop-play").click();
    await expect(page.locator("#loop-count")).toHaveText(`Step ${last} of ${last}`, { timeout: 80_000 });
    await expect(page.locator("#loop-play")).toHaveText("Play", { timeout: 30_000 });
  });
});

test.describe("Results", () => {
  test("each finding shows its sentence, its status and its chart, under the title of its paper", async ({ page }) => {
    await page.goto("./");
    await page.locator("#nav-results").click();
    await expect(page.locator("h1")).toHaveText("The main findings of the two papers, with the numbers behind them.");
    await expect(page.locator(".how-to")).toHaveText("Each chart has one sentence that says what to look at.");
    const results = await data(page, "results.json");
    const titles = [
      "Taylor expansions of feedback Nash equilibria near a linear-quadratic equilibrium",
      "A leader that commits to a feedback law: what the leader gains and what the follower pays",
    ];
    await expect(page.locator("#papers h2")).toHaveText(titles);
    let charts = 0;
    for (const paper of results.papers) {
      const section = page.locator(`#paper-${paper.key}`);
      await expect(section.locator("article.finding")).toHaveCount(paper.findings.length);
      for (const finding of paper.findings) {
        const article = section.locator(`#finding-${finding.name}`);
        await expect(article.locator("h3")).not.toBeEmpty();
        await expect(article.locator(".status")).toHaveText(finding.status);
        expect(["proved", "observed", "conjectured"]).toContain(finding.status);
        await expect(article.locator(".finding-text")).toHaveText(finding.text[0].toUpperCase() + finding.text.slice(1));
        if (finding.chart) {
          charts += 1;
          await expect(article.locator("svg.chart")).toBeVisible();
          await expect(article.locator(".look")).toHaveText(`What to look at. ${finding.look}`);
          await expect(article.locator(".chart-caption")).toHaveText(finding.caption);
        } else {
          await expect(article.locator("svg.chart")).toHaveCount(0);
        }
      }
    }
    expect(charts).toBeGreaterThanOrEqual(10);
    await expect(page.locator("#paper-commit")).toContainText(`The observed numbers in this part are for ${results.papers[1].modes} modes`);
  });

  test("the expander of a finding gives the status of the statement and the table of its chart", async ({ page }) => {
    await page.goto("./results.html");
    const results = await data(page, "results.json");
    const withChart = page.locator("#finding-no-price");
    await withChart.locator("details > summary").focus();
    await page.keyboard.press("Enter");
    await expect(withChart.locator("details .status-line")).toHaveText("Status of this statement: observed.");
    await expect(withChart.locator("details tbody tr")).toHaveCount(3);
    const chart = results.papers[1].findings.find((finding: { name: string }) => finding.name === "no-price").chart;
    await expect(withChart.locator("details tbody tr").first()).toContainText(formatNumber(chart.groups[0].bars[0].value));
    // In this chart Blue is the leader and Orange the follower, and the marks say which bar is whose.
    await expect(withChart.locator("svg.chart rect.mark.blue")).toHaveCount(3);
    await expect(withChart.locator("svg.chart circle.mark.orange")).toHaveCount(3);

    const withoutChart = page.locator("#finding-existence");
    await withoutChart.locator("details > summary").click();
    await expect(withoutChart.locator("details .status-line")).toHaveText("Status of this statement: proved.");

    // Where the rod runs away there is no bar and no number.
    await expect(page.locator("#finding-schedules svg.chart")).toContainText("runs away");
    // A chart of lines has a legend that names every line.
    await expect(page.locator("#finding-ratio .legend li")).toHaveText(["equal effort prices", "expensive first player"]);
  });

  test("both links to the papers lead to the PDF files of the repository", async ({ page }) => {
    await page.goto("./results.html");
    const files = { nash: "feedback-nash.pdf", commit: "committed-feedback.pdf" };
    for (const [key, file] of Object.entries(files)) {
      const link = page.locator(`#pdf-${key}`);
      await expect(link).toBeVisible();
      await expect(link).toHaveAttribute("href", `${REPOSITORY}/blob/main/paper/${file}`);
      await expect(link).toContainText("Read the paper (PDF)");
      // The file that the link names is in the repository, and it is a PDF.
      const path = resolve(import.meta.dirname, "..", "..", "paper", file);
      expect(existsSync(path), file).toBe(true);
      expect(readFileSync(path).subarray(0, 5).toString("latin1")).toBe("%PDF-");
    }
  });

  test("if the findings cannot be loaded, one line with Retry appears and Retry works", async ({ page, watch }) => {
    watch.allowConsoleErrors = true;
    await page.route("**/data/results.json", (route) => route.abort());
    await page.goto("./results.html");
    await expect(page.locator("#load-error")).toBeVisible();
    await expect(page.locator("#load-error")).toContainText("The findings could not be loaded.");
    await page.unroute("**/data/results.json");
    await page.locator("#retry").click();
    await expect(page.locator("#load-error")).toBeHidden();
    await expect(page.locator("article.finding").first()).toBeVisible();
  });
});

test.describe("About", () => {
  test("links to the pages Compare, How it is computed and Results", async ({ page }) => {
    await page.goto("./about.html");
    await page.locator('#how-to-use-it ~ ol a[href="./compare.html"]').click();
    await expect(page).toHaveURL(/compare\.html$/);
    await page.goBack();
    await expect(page.locator('main a[href="./how-it-is-computed.html"]')).toBeVisible();
    await expect(page.locator('main a[href="./results.html"]')).toBeVisible();
  });
});
