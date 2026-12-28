// Shared pieces of the browser tests: reading the state of the run from the
// page, and a test fixture that fails on console errors and on requests to
// other hosts.
import { expect, Page, test as base } from "@playwright/test";

export const TOUR_STORE = "pde-feedback-games.tour";
export const THEME_STORE = "pde-feedback-games.theme";

export interface RunState {
  status: string;
  rod: string;
  rule: string;
  shape: string;
  time: number;
  peak: number;
  pushBlue: number;
  pushOrange: number;
  billBlue: number;
  billOrange: number;
}

/** The state of the run, which the page records in full precision on a hidden element. */
export async function runState(page: Page): Promise<RunState> {
  const raw = await page.locator("#run-state").evaluate((node) => ({ ...(node as HTMLElement).dataset }));
  return {
    status: raw.status ?? "",
    rod: raw.rod ?? "",
    rule: raw.rule ?? "",
    shape: raw.shape ?? "",
    time: Number(raw.time),
    peak: Number(raw.peak),
    pushBlue: Number(raw.pushBlue),
    pushOrange: Number(raw.pushOrange),
    billBlue: Number(raw.billBlue),
    billOrange: Number(raw.billOrange),
  };
}

/** Waits until the run has reached a model time. */
export async function waitForTime(page: Page, time: number, timeout = 30_000): Promise<void> {
  await expect.poll(async () => (await runState(page)).time, { timeout, intervals: [100] }).toBeGreaterThanOrEqual(time);
}

/** Waits until the rod is nowhere warmer or colder than `level`. */
export async function waitForPeakBelow(page: Page, level: number, timeout = 40_000): Promise<void> {
  await expect.poll(async () => (await runState(page)).peak, { timeout, intervals: [200] }).toBeLessThan(level);
}

export async function waitForStatus(page: Page, status: string, timeout = 30_000): Promise<void> {
  await expect.poll(async () => (await runState(page)).status, { timeout, intervals: [100] }).toBe(status);
}

/** Chooses an option of a segmented control by its visible text. */
export async function choose(page: Page, text: string): Promise<void> {
  await page.locator(".options label", { hasText: text }).click();
}

/** Switches to the cubic rod and waits until its run has started. */
export async function chooseCubicRod(page: Page): Promise<void> {
  await choose(page, "Rod that fights back");
  await expect.poll(async () => (await runState(page)).rod, { timeout: 30_000, intervals: [100] }).toBe("cubic");
}

/** A point on the rod's picture: `along` from 0 to 1 across the rod, `temperature` in the units of the model. */
export async function rodPoint(page: Page, along: number, temperature: number): Promise<{ x: number; y: number }> {
  await page.locator("#rod").scrollIntoViewIfNeeded();
  const box = (await page.locator("#rod").boundingBox())!;
  const margin = box.width < 520 ? 12 : 28;
  return {
    x: box.x + margin + along * (box.width - 2 * margin),
    y: box.y + box.height * (0.55 - 0.137 * temperature),
  };
}

interface Watch {
  consoleErrors: string[];
  foreignRequests: string[];
  /** Set to true in a test that makes a request fail on purpose. */
  allowConsoleErrors: boolean;
}

/**
 * Every test gets a page whose tour invitation is already answered, and
 * fails if the page logs an error or asks another host for anything.
 */
export const test = base.extend<{ watch: Watch; firstVisit: boolean }>({
  firstVisit: [false, { option: true }],
  watch: [
    async ({ page, baseURL, firstVisit }, use) => {
      const watch: Watch = { consoleErrors: [], foreignRequests: [], allowConsoleErrors: false };
      const origin = new URL(baseURL!).origin;
      page.on("console", (message) => {
        if (message.type() === "error") watch.consoleErrors.push(message.text());
      });
      page.on("pageerror", (error) => watch.consoleErrors.push(String(error)));
      page.on("request", (request) => {
        const url = request.url();
        if (!url.startsWith(origin) && !url.startsWith("data:") && !url.startsWith("blob:")) watch.foreignRequests.push(url);
      });
      if (!firstVisit) {
        await page.addInitScript((name) => window.localStorage.setItem(name, "seen"), TOUR_STORE);
      }
      await use(watch);
      expect(watch.foreignRequests, "requests to other hosts").toEqual([]);
      if (!watch.allowConsoleErrors) expect(watch.consoleErrors, "console errors").toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
