// An automated accessibility scan of every page in both themes, with the
// panels open that a visitor can open. It also saves a picture of each state
// for a person to look at.
import AxeBuilder from "@axe-core/playwright";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { Page } from "@playwright/test";
import { choose, chooseCubicRod, expect, test, THEME_STORE, waitForPeakBelow, waitForTime } from "./helpers";

const PICTURES = resolve(import.meta.dirname, "..", "test-results", "screens");
mkdirSync(PICTURES, { recursive: true });

const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"];

/** The findings of the scan that are serious or critical, in a form that reads well in a failure message. */
async function seriousFindings(page: Page): Promise<string[]> {
  const results = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  return results.violations
    .filter((violation) => violation.impact === "serious" || violation.impact === "critical")
    .map((violation) => `${violation.id} (${violation.impact}): ${violation.nodes.map((found) => found.target.join(" ")).join("; ")}`);
}

for (const theme of ["dark", "light"]) {
  test.describe(`${theme} theme`, () => {
    test.beforeEach(async ({ page }) => {
      await page.addInitScript(([name, value]) => window.localStorage.setItem(name, value), [THEME_STORE, theme]);
    });

    test("Play has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await waitForTime(page, 0.6);
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}.png`), fullPage: true });

      // The same page with its panels open, a notice shown and the tour at a card.
      await page.locator("#details > summary").click();
      await expect(page.locator("#details .katex").first()).toBeVisible();
      await page.locator(".card.blue summary").click();
      await page.locator("#tour-start").click();
      await page.locator("#tour-next").click();
      await page.locator("#tour-next").click();
      await expect(page.locator("#tour-count")).toHaveText("Tour, step 3 of 6");
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}-open.png`), fullPage: true });
    });

    test("Play after the rod has settled, and after it ran away, has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./");
      await waitForPeakBelow(page, 1e-3);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}-settled.png`), fullPage: true });
      await page.locator(".options label", { hasText: "No one steers" }).click();
      await expect(page.locator("#notice")).toBeVisible({ timeout: 30_000 });
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}-ran-away.png`), fullPage: true });
    });

    test("Play with the rod that fights back has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./");
      await chooseCubicRod(page);
      // Under a plan the control for a drawn shape is disabled and its reason is shown.
      await choose(page, "Blue announces a plan");
      await expect(page.locator("#shape-own")).toBeDisabled();
      await expect(page.locator("#shape-gloss")).toBeVisible();
      await waitForTime(page, 0.6);
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}-cubic.png`), fullPage: true });
      // The same page with the description of this rod open.
      await page.locator("#details > summary").click();
      await expect(page.locator("#details .katex").first()).toBeVisible();
      expect(await seriousFindings(page)).toEqual([]);
      await page.locator("#details").screenshot({ path: resolve(PICTURES, `${info.project.name}-play-${theme}-cubic-details.png`) });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow).toBeLessThanOrEqual(0);
    });

    test("About has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./about.html");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(page.locator("#numbers")).toBeVisible();
      await page.locator("#how-diagram .how-box").nth(1).click();
      await expect(page.locator("#how-panel")).toBeVisible();
      await page.locator("#privacy + p + details > summary").click();
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-about-${theme}.png`), fullPage: true });
    });

    test("Compare has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./compare.html");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(page.locator("#bump-chart svg.chart")).toBeVisible();
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-compare-${theme}.png`), fullPage: true });

      // The same page for the average and the other rule, with every expander open.
      await choose(page, "Average over many shapes");
      await choose(page, "Blue expects smooth starts");
      for (const summary of await page.locator("main details > summary").all()) await summary.click();
      await expect(page.locator("#details .katex").first()).toBeVisible();
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-compare-${theme}-open.png`), fullPage: true });
    });

    test("How it is computed has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./how-it-is-computed.html");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(page.locator("#tiles .tile")).toHaveCount(3);
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-how-it-is-computed-${theme}.png`), fullPage: true });

      // The same page while the loop runs, at another step and size, with every expander open.
      await page.locator("#loop-step").focus();
      await page.keyboard.press("ArrowRight");
      await page.locator("#modes").focus();
      await page.keyboard.press("End");
      for (const summary of await page.locator("main details > summary").all()) await summary.click();
      await expect(page.locator("#details .katex").first()).toBeVisible();
      await page.locator("#loop-play").click();
      await expect(page.locator("#loop li.lit")).toHaveCount(1);
      expect(await seriousFindings(page)).toEqual([]);
      await page.locator("#loop-play").click();
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-how-it-is-computed-${theme}-open.png`), fullPage: true });
    });

    test("Results has no serious accessibility finding", async ({ page }, info) => {
      await page.goto("./results.html");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(page.locator("article.finding svg.chart").first()).toBeVisible();
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-results-${theme}.png`), fullPage: true });

      for (const summary of await page.locator("main details > summary").all()) await summary.click();
      expect(await seriousFindings(page)).toEqual([]);
      await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-results-${theme}-open.png`), fullPage: true });
    });
  });
}

test.describe("first visit", () => {
  test.use({ firstVisit: true });

  test("the invitation to the tour has no serious accessibility finding", async ({ page }, info) => {
    await page.goto("./");
    await expect(page.locator("#tour-invitation")).toBeVisible();
    await waitForTime(page, 0.3);
    expect(await seriousFindings(page)).toEqual([]);
    await page.screenshot({ path: resolve(PICTURES, `${info.project.name}-play-first-visit.png`) });
  });
});

test("no part of any page is wider than the screen", async ({ page }) => {
  for (const address of ["./", "./about.html", "./compare.html", "./how-it-is-computed.html", "./results.html"]) {
    await page.goto(address);
    if (address === "./") {
      await waitForTime(page, 0.2);
      await page.locator("#details > summary").click();
      await expect(page.locator("#details .katex").first()).toBeVisible();
    } else if (address === "./about.html") {
      await expect(page.locator("#numbers")).toBeVisible();
    } else {
      // With every expander open, so that the tables and the formulas count as well.
      await expect(page.locator("main svg.chart").first()).toBeVisible();
      for (const summary of await page.locator("main details > summary").all()) await summary.click();
      // The formulas are loaded when Details opens, and a wide one must not widen the page.
      if (address !== "./results.html") await expect(page.locator("#details .katex").first()).toBeVisible();
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, address).toBeLessThanOrEqual(0);
    // No chart is drawn wider than the place it sits in.
    const wide = await page.locator("main svg.chart").evaluateAll((charts) => charts.filter((chart) => chart.getBoundingClientRect().width > (chart.parentElement?.clientWidth ?? 0) + 1).length);
    expect(wide, address).toBe(0);
  }
});
