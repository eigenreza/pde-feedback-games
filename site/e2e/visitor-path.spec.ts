// The main path of a visitor through the site, on the production build.
import { choose, expect, rodPoint, runState, test, THEME_STORE, waitForPeakBelow, waitForStatus, waitForTime } from "./helpers";

const SETTLED = 1e-5;

test.describe("Play", () => {
  test("opens on a moving rod under Blue's committed rule, and both bills grow and then level off", async ({ page }) => {
    await page.goto("./");
    await expect(page.locator("h1")).toHaveText("Two controllers share one unstable rod. Each wants something different.");
    await expect(page.locator(".how-to")).toHaveText("Pick the rules, press Play, then drag on the rod to bump it.");
    await expect(page.locator("#rule-committed")).toBeChecked();
    // The rod is moving within three seconds of arriving.
    await waitForTime(page, 0.2, 3_000);
    const picture = () => page.locator("#rod").evaluate((canvas) => (canvas as HTMLCanvasElement).toDataURL());
    const first = await picture();
    await waitForTime(page, 0.6);
    expect(await picture()).not.toBe(first);

    await expect(page.locator("#bill-blue")).toBeVisible();
    await expect(page.locator("#bill-orange")).toBeVisible();
    const early = await runState(page);
    await waitForTime(page, early.time + 0.8);
    const later = await runState(page);
    expect(later.billBlue).toBeGreaterThan(early.billBlue);
    expect(later.billOrange).toBeGreaterThan(early.billOrange);
    const earlyGrowth = (later.billBlue - early.billBlue) / (later.time - early.time);

    await waitForPeakBelow(page, 1e-3);
    const settled = await runState(page);
    await waitForTime(page, settled.time + 0.8);
    const after = await runState(page);
    const lateGrowth = (after.billBlue - settled.billBlue) / (after.time - settled.time);
    expect(lateGrowth).toBeGreaterThanOrEqual(0);
    expect(lateGrowth).toBeLessThan(1e-3 * earlyGrowth);
    await expect(page.locator("#bill-blue")).toHaveText(after.billBlue.toFixed(2));
    await expect(page.locator("#rod-description")).toContainText("Blue commits to a rule.");
  });

  test("with no one steering the rod runs away and the run stops with a plain message", async ({ page }) => {
    await page.goto("./");
    await choose(page, "No one steers");
    await expect(page.locator("#rule-gloss")).toHaveText("The rod runs away. This is why control is needed.");
    await waitForStatus(page, "stopped");
    await expect(page.locator("#notice")).toBeVisible();
    await expect(page.locator("#notice")).toContainText("The rod ran away.");
    await expect(page.locator("#play")).toHaveText("Play");
  });

  test("from the default shape Blue's final bill under its rule is not above its bill as a rival", async ({ page, request }) => {
    await page.goto("./");
    const final = async (rule: string) => {
      await choose(page, rule);
      await waitForTime(page, 0.2);
      await waitForPeakBelow(page, SETTLED);
      return runState(page);
    };
    const rivals = await final("Rivals");
    const committed = await final("Blue commits to a rule");
    expect(rivals.shape).toBe("one-hump");
    expect(committed.shape).toBe("one-hump");
    expect(committed.billBlue).toBeLessThanOrEqual(rivals.billBlue);

    // The page arrives at the bills that the data file of the About page quotes for this shape.
    const about = await (await request.get("./data/about.json")).json();
    const quoted = about.preset_bills;
    expect(Math.abs(rivals.billBlue - quoted.rivals["one-hump"][0])).toBeLessThan(1e-4);
    expect(Math.abs(rivals.billOrange - quoted.rivals["one-hump"][1])).toBeLessThan(1e-4);
    expect(Math.abs(committed.billBlue - quoted.committed["one-hump"][0])).toBeLessThan(1e-4);
    expect(Math.abs(committed.billOrange - quoted.committed["one-hump"][1])).toBeLessThan(1e-4);
  });

  test("a bump under Blue's rule: Blue reacts at once and the sentence says so", async ({ page, isMobile }) => {
    await page.goto("./");
    await expect(page.locator("#rule-caption")).toContainText("On a single shape it can cost Blue more than playing as a rival.");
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
    expect(after.time).toBe(before.time);
    expect(Math.abs(after.pushBlue - before.pushBlue)).toBeGreaterThan(0.05);
    expect(after.peak).toBeGreaterThan(before.peak);
    await expect(page.locator("#sentence")).toHaveText("Blue committed to a rule, so it reacts to the bump at once.");

    // The rod goes on from the bumped shape and settles again.
    await page.locator("#play").click();
    await waitForStatus(page, "running");
    await waitForTime(page, after.time + 0.3);
    expect((await runState(page)).billBlue).toBeGreaterThan(after.billBlue);
  });

  test("a bump under a plan: Blue keeps to its schedule, Orange reacts, and the sentence says so", async ({ page, isMobile }) => {
    await page.goto("./");
    await choose(page, "Blue announces a plan");
    await expect(page.locator("#rule-caption")).toHaveText("Blue's plan is worked out for the starting shape when the run starts. A bump does not change it.");
    await page.locator("#restart").click();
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

  test("the keyboard control bumps the rod, and a bump that is too large is reduced with one line", async ({ page }) => {
    await page.goto("./");
    await waitForTime(page, 0.3);
    await page.locator("#play").click();
    await waitForStatus(page, "paused");
    const before = await runState(page);
    await page.locator("#bump-size").focus();
    await page.keyboard.press("End");
    await page.locator("#bump").focus();
    await page.keyboard.press("Enter");
    const after = await runState(page);
    expect(after.peak).toBeGreaterThan(before.peak);
    await expect(page.locator("#notice")).toBeHidden();
    for (let i = 0; i < 4; i++) await page.keyboard.press("Enter");
    await expect(page.locator("#notice")).toHaveText("That bump is larger than the rules were made for, so it was reduced.");
    expect((await runState(page)).peak).toBeLessThan(1.9);
  });

  test("a shape drawn on the rod becomes the start of the run", async ({ page }) => {
    await page.goto("./");
    await choose(page, "Draw your own");
    await waitForStatus(page, "drawing");
    await expect(page.locator("#shape-gloss")).toContainText("Drag along the rod to draw a shape");
    expect((await runState(page)).peak).toBe(0);
    const from = await rodPoint(page, 0.15, 0.2);
    const top = await rodPoint(page, 0.5, 0.9);
    const to = await rodPoint(page, 0.85, 0.3);
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(top.x, top.y, { steps: 12 });
    await page.mouse.move(to.x, to.y, { steps: 12 });
    await page.mouse.up();
    const drawn = await runState(page);
    expect(drawn.status).toBe("drawing");
    expect(drawn.peak).toBeGreaterThan(0.5);
    await page.locator("#play").click();
    await waitForStatus(page, "running");
    await waitForTime(page, 0.5);
    const running = await runState(page);
    expect(running.shape).toBe("own");
    expect(running.billBlue).toBeGreaterThan(0);
    expect(running.billOrange).toBeGreaterThan(0);
  });

  test("a shape can be built and run with the keyboard alone", async ({ page }) => {
    await page.goto("./");
    await page.locator("#shape-one-hump").focus();
    for (let i = 0; i < 4; i++) await page.keyboard.press("ArrowRight");
    await expect(page.locator("#shape-own")).toBeChecked();
    await waitForStatus(page, "drawing");
    await page.locator("#play").focus();
    await page.keyboard.press("Enter");
    await expect(page.locator("#notice")).toHaveText("Drag along the rod to draw a shape first.");
    await page.locator("#bump").focus();
    await page.keyboard.press("Enter");
    expect((await runState(page)).peak).toBeGreaterThan(0.2);
    await page.locator("#play").focus();
    await page.keyboard.press("Enter");
    await waitForStatus(page, "running");
    await waitForTime(page, 0.3);
  });

  test("a change of rules or of shape starts a run at once", async ({ page }) => {
    await page.goto("./");
    await waitForTime(page, 2);
    const beforeRule = await runState(page);
    await choose(page, "Team");
    const afterRule = await runState(page);
    expect(afterRule.rule).toBe("team");
    // A new run starts from the beginning, so its clock is behind the clock of the run before.
    expect(afterRule.time).toBeLessThan(beforeRule.time);
    await waitForTime(page, afterRule.time + 2);
    const beforeShape = await runState(page);
    await choose(page, "Two humps");
    const afterShape = await runState(page);
    expect(afterShape.shape).toBe("two-humps");
    expect(afterShape.time).toBeLessThan(beforeShape.time);
    await waitForTime(page, afterShape.time + 0.05, 1_000);
    await expect(page.locator("#sentence")).toHaveText("Blue and Orange share one bill, so each also works for the other.");
  });

  test("Details shows the equation, drawn by the site's own renderer, with the parameters and the links", async ({ page }) => {
    await page.goto("./");
    await page.locator("#details > summary").click();
    await expect(page.locator("#details .katex").first()).toBeVisible();
    const body = page.locator("#details-body");
    const data = await (await page.request.get("./data/play-linear.json")).json();
    await expect(body).toContainText(`${data.model.modes} cosine modes`);
    await expect(body).toContainText("matrix gain");
    await expect(body).toContainText("Range of validity");
    await expect(body.locator('a[href$="/docs/setting.md"]')).toBeVisible();
    await expect(body.locator('a[href$="/docs/site.md"]')).toBeVisible();
    await expect(body.locator('a[href$="/paper/feedback-nash.pdf"]')).toBeVisible();
    await expect(body.locator('a[href$="/paper/committed-feedback.pdf"]')).toBeVisible();
    await page.locator(".card.blue summary").click();
    await expect(page.locator(".card.blue .card-details")).toContainText("Rod away from target");
    await expect(page.locator(".card.blue .card-details")).toContainText("Effort");
  });

  test("the hint to bump the rod appears once, near the rod", async ({ page }) => {
    await page.goto("./");
    await expect(page.locator("#hint")).toBeHidden();
    await waitForTime(page, 1.6);
    await expect(page.locator("#hint")).toBeVisible();
    await expect(page.locator("#hint")).toHaveText("Try bumping the rod");
    await page.locator("#bump").click();
    await expect(page.locator("#hint")).toBeHidden();
    await choose(page, "Rivals");
    await waitForTime(page, 1.8);
    await expect(page.locator("#hint")).toBeHidden();
  });

  test("the theme switch changes the theme and the choice is kept", async ({ page }) => {
    await page.goto("./");
    const theme = () => page.evaluate(() => document.documentElement.dataset.theme);
    const first = await theme();
    await page.locator("#theme-toggle").click();
    const second = await theme();
    expect(second).not.toBe(first);
    expect(await page.evaluate((name) => window.localStorage.getItem(name), THEME_STORE)).toBe(second);
    await page.reload();
    expect(await theme()).toBe(second);
  });

  test("if the rules cannot be loaded, one line with Retry appears and Retry works", async ({ page, watch }) => {
    watch.allowConsoleErrors = true;
    await page.route("**/data/play-linear.json", (route) => route.abort());
    await page.goto("./");
    await expect(page.locator("#load-error")).toBeVisible();
    await expect(page.locator("#load-error")).toContainText("The rules could not be loaded.");
    await expect(page.locator("#nav-about")).toBeVisible();
    await page.unroute("**/data/play-linear.json");
    await page.locator("#retry").click();
    await expect(page.locator("#load-error")).toBeHidden();
    await waitForTime(page, 0.2);
  });
});

test.describe("Play with reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });

  test("the rod starts paused on a still frame with a Play button", async ({ page }) => {
    await page.goto("./");
    await waitForStatus(page, "paused");
    await expect(page.locator("#play")).toHaveText("Play");
    await page.waitForTimeout(500);
    const still = await runState(page);
    expect(still.time).toBe(0);
    expect(still.peak).toBeGreaterThan(0.5);
    await page.locator("#play").click();
    await waitForStatus(page, "running");
    await waitForTime(page, 0.2);
  });
});

test.describe("The tour", () => {
  const CARDS = [
    "This rod heats itself where it is warm. Left alone, it runs away.",
    "Blue pushes here, Orange pushes there. Each has its own bill.",
    "These are the rules of the game. Try Rivals.",
    "Now let Blue commit to a rule, and watch the bills.",
    "Bump the rod. Then try the same under a plan.",
    "Want the full comparison, or to see how the rule is found? Visit Compare and How it is computed.",
  ];

  test("starts from the header and steps through all six cards", async ({ page }) => {
    await page.goto("./");
    await page.locator("#tour-start").click();
    const card = page.locator("#tour-card");
    for (let i = 0; i < CARDS.length; i++) {
      await expect(card).toBeVisible();
      await expect(card).toBeInViewport();
      await expect(page.locator("#tour-count")).toHaveText(`Tour, step ${i + 1} of ${CARDS.length}`);
      await expect(page.locator("#tour-text")).toHaveText(CARDS[i]);
      await expect(page.locator(".tour-target")).toHaveCount(1);
      if (i === 2) {
        // The page stays usable while the tour is open.
        await choose(page, "Rivals");
        expect((await runState(page)).rule).toBe("rivals");
        await expect(card).toBeVisible();
      }
      await page.locator("#tour-next").click();
    }
    await expect(card).toHaveCount(0);
    await expect(page.locator(".tour-target")).toHaveCount(0);
  });

  test("works with the keyboard: Next, Back, and Escape to close", async ({ page }) => {
    await page.goto("./");
    await page.locator("#tour-start").focus();
    await page.keyboard.press("Enter");
    await expect(page.locator("#tour-card")).toBeFocused();
    await expect(page.locator("#tour-back")).toBeDisabled();
    await page.keyboard.press("Tab");
    await expect(page.locator("#tour-next")).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("#tour-text")).toHaveText(CARDS[1]);
    await expect(page.locator("#tour-next")).toBeFocused();
    await page.keyboard.press("Shift+Tab");
    await expect(page.locator("#tour-back")).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("#tour-text")).toHaveText(CARDS[0]);
    await page.keyboard.press("Escape");
    await expect(page.locator("#tour-card")).toHaveCount(0);
    await expect(page.locator("#tour-start")).toBeFocused();
  });

  test("Skip closes the tour", async ({ page }) => {
    await page.goto("./");
    await page.locator("#tour-start").click();
    await page.locator("#tour-skip").click();
    await expect(page.locator("#tour-card")).toHaveCount(0);
  });
});

test.describe("The first visit", () => {
  test.use({ firstVisit: true });

  test("offers the tour once, without blocking the page, and remembers the answer", async ({ page }) => {
    await page.goto("./");
    const invitation = page.locator("#tour-invitation");
    await expect(invitation).toBeVisible();
    await expect(invitation).toContainText("A short tour shows what to try first.");
    // The page is in use while the invitation is open.
    await choose(page, "Rivals");
    expect((await runState(page)).rule).toBe("rivals");
    await expect(invitation).toBeVisible();
    await page.locator("#invitation-close").click();
    await expect(invitation).toHaveCount(0);
    await page.reload();
    await waitForTime(page, 0.1);
    await expect(page.locator("#tour-invitation")).toHaveCount(0);
  });

  test("the invitation starts the tour, also from the About page", async ({ page }) => {
    await page.goto("./about.html");
    await expect(page.locator("#tour-invitation")).toBeVisible();
    await page.locator("#invitation-start").click();
    await expect(page).toHaveURL(/\/(index\.html)?$/);
    await expect(page.locator("#tour-card")).toBeVisible();
    await expect(page.locator("#tour-count")).toHaveText("Tour, step 1 of 6");
    await expect(page.locator("#tour-invitation")).toHaveCount(0);
  });
});

test.describe("About", () => {
  test("has its three headings, the numbers, the tour button, the repository link and the footer line", async ({ page, request }) => {
    await page.goto("./");
    await page.locator("#nav-about").click();
    await expect(page).toHaveURL(/about\.html$/);
    for (const heading of ["What this is", "How to use it", "What to notice", "How it works", "Limits", "Privacy", "Sources and licenses"]) {
      await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
    }
    await expect(page.locator("main")).toContainText(
      "Two controllers act on the same unstable rod, and each wants something different. If one of them commits to a rule in advance, the other adapts.",
    );

    // The numbers are the ones in the data file, and the changes are computed from them.
    const about = await (await page.request.get("./data/about.json")).json();
    const { rivals, committed } = about.average_bills;
    await expect(page.locator("#n-blue-rivals")).toHaveText(rivals[0].toFixed(2));
    await expect(page.locator("#n-blue-committed")).toHaveText(committed[0].toFixed(2));
    await expect(page.locator("#n-orange-rivals")).toHaveText(rivals[1].toFixed(2));
    await expect(page.locator("#n-orange-committed")).toHaveText(committed[1].toFixed(2));
    await expect(page.locator("#n-blue-change")).toHaveText(`${((100 * (rivals[0] - committed[0])) / rivals[0]).toFixed(1)} percent less`);
    await expect(page.locator("#n-orange-change")).toHaveText(`${((100 * (committed[1] - rivals[1])) / rivals[1]).toFixed(1)} percent more`);
    const best = about.rules_found[0];
    await expect(page.locator('[data-fill="best"]')).toContainText(best.blue.toFixed(2));
    await expect(page.locator('[data-fill="best"]')).toContainText(best.orange.toFixed(2));

    await expect(page.locator("#about-repository")).toHaveAttribute("href", "https://github.com/eigenreza/pde-feedback-games");
    await expect(page.locator("#repository-link")).toHaveAttribute("href", "https://github.com/eigenreza/pde-feedback-games");
    await expect(page.locator("#repository-link")).toHaveAccessibleName("Repository on GitHub");
    // The notices of the bundled code and fonts are served with the site.
    const notices = await request.get(new URL(await page.locator("#about-notices").getAttribute("href") ?? "", page.url()).href);
    expect(notices.ok()).toBe(true);
    const noticeText = await notices.text();
    expect(noticeText).toContain("SIL Open Font License, Version 1.1");
    expect(noticeText).toContain("Permission is hereby granted");
    // The three licenses are there in full: two copies of the MIT text with their own copyright lines, and the font license.
    expect(noticeText.split("Permission is hereby granted, free of charge, to any person obtaining a copy\nof this software").length - 1).toBe(2);
    expect(noticeText).toContain("Khan Academy and other contributors");
    expect(noticeText).toContain("VoidZero Inc. and Vite contributors");
    expect(noticeText).toContain("SIL OPEN FONT LICENSE Version 1.1");
    expect(noticeText).toContain("OTHER DEALINGS IN THE FONT SOFTWARE.");
    const fontLicense = await request.get(new URL(await page.locator("#about-font-license").getAttribute("href") ?? "", page.url()).href);
    expect(fontLicense.ok()).toBe(true);
    expect(await fontLicense.text()).toContain("SIL OPEN FONT LICENSE Version 1.1");
    const footer = page.locator("#site-footer");
    await expect(footer).toContainText("Developed by Reza Azad Gholami");
    await expect(footer.getByRole("link", { name: "Repository" })).toHaveAttribute("href", "https://github.com/eigenreza/pde-feedback-games");
    await footer.getByRole("link", { name: "Sources and licenses" }).click();
    await expect(page).toHaveURL(/about\.html#sources$/);
    await expect(page.locator("#sources")).toBeInViewport();
    await expect(page.locator('main a[href$="/paper/feedback-nash.pdf"]')).toBeVisible();
    await expect(page.locator('main a[href$="/paper/committed-feedback.pdf"]')).toBeVisible();

    await page.locator("#about-tour").click();
    await expect(page.locator("#tour-card")).toBeVisible();
    await expect(page.locator("#tour-text")).toHaveText("This rod heats itself where it is warm. Left alone, it runs away.");
    await waitForTime(page, 0.2);
  });

  test("the header's tour control leads from About to the tour on the Play page", async ({ page }) => {
    await page.goto("./about.html");
    await page.locator("#tour-start").click();
    await expect(page.locator("#tour-card")).toBeVisible();
    await expect(page.locator("#rule-committed")).toBeChecked();
  });

  test("the diagram has four boxes that open their explanations with the keyboard", async ({ page }) => {
    await page.goto("./about.html");
    const boxes = page.locator("#how-diagram .how-box");
    await expect(boxes).toHaveCount(4);
    await expect(page.locator("#how-panel")).toBeHidden();
    await boxes.nth(0).focus();
    await page.keyboard.press("Enter");
    const panel = page.locator("#how-panel");
    await expect(panel).toBeVisible();
    await expect(panel.locator("h3")).toHaveText("The equation of the rod");
    await expect(panel.locator('a[href$="/docs/setting.md"]')).toBeVisible();
    await expect(boxes.nth(0)).toHaveAttribute("aria-expanded", "true");
    await page.keyboard.press("Tab");
    await expect(boxes.nth(1)).toBeFocused();
    await page.keyboard.press("Space");
    await expect(panel.locator("h3")).toHaveText("A few wave shapes");
    const about = await (await page.request.get("./data/about.json")).json();
    await expect(panel).toContainText(`a sum of ${about.modes} wave shapes`);
    await boxes.nth(2).click();
    await expect(panel.locator('a[href$="/docs/solution-concepts.md"]')).toBeVisible();
    await expect(panel.locator('a[href$="/docs/linear-quadratic.md"]')).toBeVisible();
    await boxes.nth(3).click();
    await expect(panel.locator('a[href$="/docs/evaluation.md"]')).toBeVisible();
    await boxes.nth(3).click();
    await expect(panel).toBeHidden();
  });
});
