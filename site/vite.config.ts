import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

/**
 * Puts the notices of the third-party code and fonts into the built site,
 * which contains them. The text is the file of the repository, unchanged.
 */
function thirdPartyNotices(): Plugin {
  return {
    name: "third-party-notices",
    generateBundle() {
      this.emitFile({
        type: "asset",
        fileName: "third-party-notices.txt",
        source: readFileSync(resolve(import.meta.dirname, "..", "THIRD_PARTY.md"), "utf-8"),
      });
    },
  };
}

// Relative asset paths, so that the built site works from any folder of a static host.
export default defineConfig({
  base: "./",
  plugins: [thirdPartyNotices()],
  build: {
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      input: {
        play: resolve(import.meta.dirname, "index.html"),
        compare: resolve(import.meta.dirname, "compare.html"),
        method: resolve(import.meta.dirname, "how-it-is-computed.html"),
        results: resolve(import.meta.dirname, "results.html"),
        about: resolve(import.meta.dirname, "about.html"),
      },
    },
  },
  // The unit tests live in tests/. The tests in e2e/ run in a browser and belong to Playwright.
  test: { include: ["tests/**/*.test.ts"] },
});
