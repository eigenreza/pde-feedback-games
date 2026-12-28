import { defineConfig } from "@playwright/test";

// The tests run against the production build, served by `vite preview`.
// Set SITE_URL to run them against a published copy of the site instead.
// BROWSER_CHANNEL chooses the installed browser: "msedge" or "chrome".
const PORT = 4173;
const published = process.env.SITE_URL;

export default defineConfig({
  testDir: "e2e",
  outputDir: "test-results/e2e",
  timeout: 90_000,
  fullyParallel: true,
  // The runs are timed by the browser's frames, so few pages are open at once.
  workers: 3,
  forbidOnly: true,
  reporter: [["list"], ["html", { outputFolder: "playwright-report", open: "never" }]],
  use: {
    baseURL: published ?? `http://localhost:${PORT}/`,
    channel: process.env.BROWSER_CHANNEL ?? "msedge",
    trace: "retain-on-failure",
  },
  webServer: published
    ? undefined
    : {
        command: `npx vite preview --port ${PORT} --strictPort`,
        url: `http://localhost:${PORT}/`,
        reuseExistingServer: false,
        timeout: 60_000,
      },
  projects: [
    { name: "desktop", use: { viewport: { width: 1280, height: 800 } } },
    { name: "phone", use: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true } },
  ],
});
