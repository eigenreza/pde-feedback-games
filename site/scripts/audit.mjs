// Runs Lighthouse on every page of the production build, for a phone and for
// a desktop screen, in the categories accessibility and best practices. The
// reports are written under test-results/lighthouse, and the scores are
// printed. The script fails if a score is below the limit.
//
// It uses the Chrome that is installed. Set CHROME_PATH to the program file
// of another Chromium-based browser to use that one instead.

import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { launch } from "chrome-launcher";
import lighthouse, { desktopConfig } from "lighthouse";
import { preview } from "vite";

const ROOT = resolve(import.meta.dirname, "..");
const REPORTS = resolve(ROOT, "test-results", "lighthouse");
const PORT = 4174;
const PAGES = [
  ["play", ""],
  ["compare", "compare.html"],
  ["how-it-is-computed", "how-it-is-computed.html"],
  ["results", "results.html"],
  ["about", "about.html"],
];
const SCREENS = ["phone", "desktop"];
const CATEGORIES = ["accessibility", "best-practices"];
/** Lowest score, out of 100, that passes. */
const LIMIT = 95;

mkdirSync(REPORTS, { recursive: true });
const server = await preview({ root: ROOT, preview: { port: PORT, strictPort: true }, logLevel: "error" });
const chrome = await launch({ chromeFlags: ["--headless=new"] });
let failed = false;

try {
  for (const [name, path] of PAGES) {
    for (const screen of SCREENS) {
      const address = `http://localhost:${PORT}/${path}`;
      const flags = { port: chrome.port, output: ["html", "json"], onlyCategories: CATEGORIES, logLevel: "error" };
      // Without a configuration Lighthouse emulates a phone.
      const result = await lighthouse(address, flags, screen === "desktop" ? desktopConfig : undefined);
      const [html, json] = result.report;
      writeFileSync(resolve(REPORTS, `${name}-${screen}.html`), html);
      writeFileSync(resolve(REPORTS, `${name}-${screen}.json`), json);
      const scores = CATEGORIES.map((category) => Math.round(result.lhr.categories[category].score * 100));
      console.log(`${name}, ${screen}: ${CATEGORIES.map((category, index) => `${category} ${scores[index]}`).join(", ")}`);
      if (scores.some((score) => score < LIMIT)) failed = true;
      // Every audit that did not pass in full is listed, so that a lower score explains itself.
      for (const category of CATEGORIES) {
        for (const reference of result.lhr.categories[category].auditRefs) {
          const audit = result.lhr.audits[reference.id];
          if (audit.score !== null && audit.score < 1) console.log(`  not passed: ${audit.id} (${audit.title})`);
        }
      }
    }
  }
} finally {
  await chrome.kill();
  await new Promise((done) => server.httpServer.close(done));
}

if (failed) {
  console.error(`a score is below ${LIMIT}`);
  process.exit(1);
}
