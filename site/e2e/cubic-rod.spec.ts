// The second rod of the Play page, on the production build: the switch, the
// rules that are valid near rest only, and the plan that exists for the
// preset shapes only.
import { choose, chooseCubicRod, expect, rodPoint, runState, test, waitForPeakBelow, waitForStatus, waitForTime } from "./helpers";

const DATA = "**/data/play-cubic.json";
const SETTLED = 1e-5;

test.describe("The rod that fights back", () => {
  test("its data and its code are fetched only when it is chosen, and under the default rules the rod settles", async ({ page, request }) => {
    const fetched: string[] = [];
    const code: string[] = [];
    page.on("request", (sent) => {
      if (sent.url().endsWith("play-cubic.json")) fetched.push(sent.url());
      if (/cubic-model[^/]*\.js$/.test(sent.url())) code.push(sent.url());
    });
    await page.goto("./");
    await waitForTime(page, 3);
    await expect(page.locator("#rods legend")).toHaveText("Rod");
    await expect(page.locator("#rod-linear")).toBeChecked();
    await expect(page.locator("#rod-gloss")).toHaveText("Nothing holds the heat back.");
    const before = await runState(page);
    expect(before.rod).toBe("linear");
    expect(fetched).toEqual([]);
    expect(code).toEqual([]);

    await chooseCubicRod(page);
    expect(fetched.length).toBe(1);
    expect(code.length).toBe(1);
    await expect(page.locator("#rod-cubic")).toBeChecked();
    await expect(page.locator("#rod-gloss")).toHaveText("The further from rest, the harder it pulls back.");
    const started = await runState(page);
    expect(started.rule).toBe("committed");
    expect(started.shape).toBe("one-hump");
    expect(started.status).toBe("running");
    // The switch starts a run from the beginning, so its clock is behind the clock of the run before.
    expect(started.time).toBeLessThan(before.time);

    await waitForPeakBelow(page, SETTLED);
    const settled = await runState(page);
    expect(settled.status).toBe("running");
    await expect(page.locator("#notice")).toBeHidden();
    // The page arrives at the bills that the data file records for this shape.
    const data = await (await request.get("./data/play-cubic.json")).json();
    const [blue, orange] = data.bills.committed["one-hump"];
    expect(Math.abs(settled.billBlue - blue)).toBeLessThan(1e-4);
    expect(Math.abs(settled.billOrange - orange)).toBeLessThan(1e-4);
    await expect(page.locator("#rod-description")).toContainText("The rod has settled.");
  });

  test("going back to the simple rod starts its run again without a second fetch", async ({ page }) => {
    const fetched: string[] = [];
    page.on("request", (sent) => {
      if (sent.url().endsWith("play-cubic.json")) fetched.push(sent.url());
    });
    await page.goto("./");
    await chooseCubicRod(page);
    await waitForTime(page, 0.4);
    await choose(page, "Simple rod");
    await expect.poll(async () => (await runState(page)).rod).toBe("linear");
    await waitForTime(page, 0.2);
    await chooseCubicRod(page);
    await waitForTime(page, 0.2);
    expect(fetched.length).toBe(1);
  });

  test("under a plan, Draw your own is disabled with a one-line reason", async ({ page }) => {
    await page.goto("./");
    await chooseCubicRod(page);
    await expect(page.locator("#shape-own")).toBeEnabled();
    await choose(page, "Blue announces a plan");
    await expect(page.locator("#rule-caption")).toHaveText("Blue's plan was worked out in advance for this starting shape. A bump does not change it.");
    await expect(page.locator("#shape-own")).toBeDisabled();
    await expect(page.locator("#shape-gloss")).toHaveText("For this rod a plan is worked out in advance, so it exists for the preset shapes only.");
    await waitForTime(page, 0.3);
    expect((await runState(page)).rule).toBe("plan");
    // The preset shapes stay available, each with its own plan.
    await choose(page, "Two humps");
    await waitForTime(page, 0.3);
    expect((await runState(page)).shape).toBe("two-humps");
    await expect(page.locator("#shape-gloss")).toBeVisible();

    await choose(page, "Rivals");
    await expect(page.locator("#shape-own")).toBeEnabled();
    await expect(page.locator("#shape-gloss")).toBeHidden();
    // On the simple rod a plan exists for every start.
    await choose(page, "Blue announces a plan");
    await choose(page, "Simple rod");
    await expect.poll(async () => (await runState(page)).rod).toBe("linear");
    await expect(page.locator("#shape-own")).toBeEnabled();
    await expect(page.locator("#shape-gloss")).toBeHidden();
  });

  test("a drawn shape goes back to a preset when the rules change to a plan", async ({ page }) => {
    await page.goto("./");
    await chooseCubicRod(page);
    await choose(page, "Draw your own");
    await waitForStatus(page, "drawing");
    await page.locator("#bump").click();
    expect((await runState(page)).peak).toBeGreaterThan(0.2);
    await choose(page, "Blue announces a plan");
    await expect(page.locator("#shape-one-hump")).toBeChecked();
    await expect(page.locator("#shape-own")).toBeDisabled();
    await expect(page.locator("#shape-gloss")).toContainText("it exists for the preset shapes only");
    await waitForStatus(page, "running");
    expect((await runState(page)).shape).toBe("one-hump");
  });

  test("a bump under a plan: Blue keeps to its schedule and Orange reacts", async ({ page, isMobile }) => {
    await page.goto("./");
    await chooseCubicRod(page);
    await choose(page, "Blue announces a plan");
    await waitForTime(page, 0.5);
    await page.locator("#play").click();
    await waitForStatus(page, "paused");
    const before = await runState(page);
    const point = await rodPoint(page, 0.25, 1.2);
    if (isMobile) await page.touchscreen.tap(point.x, point.y);
    else {
      await page.mouse.move(point.x, point.y);
      await page.mouse.down();
      await page.mouse.up();
    }
    const after = await runState(page);
    expect(after.peak).toBeGreaterThan(before.peak);
    expect(after.pushBlue).toBe(before.pushBlue);
    expect(Math.abs(after.pushOrange - before.pushOrange)).toBeGreaterThan(0.05);
    await expect(page.locator("#sentence")).toContainText("Blue is following a plan made before the bump, so it does not react to it.");
  });

  test("bumps beyond the trusted size are reduced with one line, and the run goes on", async ({ page, request }) => {
    await page.goto("./");
    await chooseCubicRod(page);
    await waitForTime(page, 0.3);
    await page.locator("#play").click();
    await waitForStatus(page, "paused");
    await page.locator("#bump-size").focus();
    await page.keyboard.press("End");
    await page.locator("#bump").focus();
    await page.keyboard.press("Enter");
    await expect(page.locator("#notice")).toBeHidden();
    for (let i = 0; i < 6; i++) await page.keyboard.press("Enter");
    await expect(page.locator("#notice")).toHaveText("That bump is larger than the rules were made for, so it was reduced.");
    // The rod is hot where it was bumped, and far cooler than the same bumps would make the simple rod.
    const data = await (await request.get("./data/play-cubic.json")).json();
    const bumped = await runState(page);
    expect(bumped.peak).toBeGreaterThan(data.trusted.radius);
    expect(bumped.peak).toBeLessThan(1.5);
    await page.locator("#play").click();
    await waitForStatus(page, "running");
    await waitForPeakBelow(page, 1e-3);
    expect((await runState(page)).status).toBe("running");
  });

  test("with no one steering the rod leaves rest, stays away and the run goes on", async ({ page }) => {
    await page.goto("./");
    await chooseCubicRod(page);
    await choose(page, "No one steers");
    await expect(page.locator("#rule-gloss")).toHaveText("The rod drifts away from rest and stays away. This is why control is needed.");
    await waitForTime(page, 6);
    const first = await runState(page);
    expect(first.status).toBe("running");
    expect(first.peak).toBeGreaterThan(1.3);
    expect(first.peak).toBeLessThan(1.5);
    await waitForTime(page, first.time + 0.5);
    const second = await runState(page);
    expect(Math.abs(second.peak - first.peak)).toBeLessThan(1e-3);
    expect(second.billBlue).toBeGreaterThan(first.billBlue);
    await expect(page.locator("#notice")).toBeHidden();
    await expect(page.locator("#sentence")).toContainText("it stays away from rest");
  });

  test("Details names the equation with its cubic term and the trusted sizes from the data file", async ({ page, request }) => {
    await page.goto("./");
    await page.locator("#details > summary").click();
    await expect(page.locator("#details-body")).toContainText("The simple rod is a linear reaction-diffusion equation");
    await chooseCubicRod(page);
    const body = page.locator("#details-body");
    await expect(body).toContainText("The rod that fights back is a reaction-diffusion equation with a cubic term");
    await expect(page.locator("#details .katex").first()).toBeVisible();
    await expect(page.locator("#details [data-tex]")).toHaveCount(0);
    const data = await (await request.get("./data/play-cubic.json")).json();
    await expect(body).toContainText(`within the size ${data.trusted.radius} and pauses a run beyond the size ${data.trusted.pause_radius}`);
    await expect(body).toContainText(`a polynomial of degree 3 in the coefficients of the wave shapes, with ${data.rules.rivals.u1.monomials.length} terms`);
    await expect(body).toContainText("No plan exists for a shape that you draw.");
  });

  test("if its data cannot be loaded, the page stays on the simple rod and offers Retry", async ({ page, watch }) => {
    watch.allowConsoleErrors = true;
    await page.route(DATA, (route) => route.abort());
    await page.goto("./");
    await waitForTime(page, 0.3);
    await choose(page, "Rod that fights back");
    await expect(page.locator("#rod-error")).toBeVisible();
    await expect(page.locator("#rod-error")).toContainText("This rod could not be loaded.");
    await expect(page.locator("#rod-linear")).toBeChecked();
    const during = await runState(page);
    expect(during.rod).toBe("linear");
    await waitForTime(page, during.time + 0.2);
    await page.unroute(DATA);
    await page.locator("#rod-retry").click();
    await expect.poll(async () => (await runState(page)).rod, { timeout: 30_000 }).toBe("cubic");
    await expect(page.locator("#rod-error")).toBeHidden();
    await expect(page.locator("#rod-cubic")).toBeChecked();
  });

  test("the tour goes back to the simple rod, which its first card describes", async ({ page }) => {
    await page.goto("./");
    await waitForTime(page, 1);
    await chooseCubicRod(page);
    await expect(page.locator("#rod-cubic")).toBeChecked();
    await page.locator("#tour-start").click();
    await expect(page.locator("#tour-card")).toBeVisible();
    await expect(page.locator("#rod-linear")).toBeChecked();
    await expect(page.locator("#rod-gloss")).toHaveText("Nothing holds the heat back.");
    expect((await runState(page)).rod).toBe("linear");
  });
});
