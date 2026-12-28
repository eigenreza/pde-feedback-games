// The Results page against its data file.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { summaryOf, tableOf } from "../src/chart-math";
import { PAPERS } from "../src/links";
import { findingText, findingTitle, ResultsData, resultsFacts, settingNote } from "../src/results-facts";

const data = JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", "results.json"), "utf-8")) as ResultsData;
const findings = data.papers.flatMap((paper) => paper.findings);

describe("the findings of the Results page", () => {
  for (const [fact, holds] of Object.entries(resultsFacts(data))) {
    it(fact, () => expect(holds).toBe(true));
  }

  it("belong to the two papers that the site links to", () => {
    expect(data.papers.map((paper) => paper.key)).toEqual(PAPERS.map((paper) => paper.key));
    for (const paper of PAPERS) expect(paper.href.endsWith(".pdf")).toBe(true);
  });

  it("are shown as sentences that start with a capital letter and are otherwise unchanged", () => {
    for (const finding of findings) {
      const text = findingText(finding);
      expect(text.slice(1)).toBe(finding.text.slice(1));
      expect(text[0]).toBe(finding.text[0].toUpperCase());
    }
  });

  it("have headings without numbers", () => {
    for (const finding of findings) expect(findingTitle(finding.name)).not.toMatch(/[0-9]/);
    expect(findingTitle("some-later-finding")).toBe("Some later finding");
  });

  it("state the setting of the second paper from the data file", () => {
    const [nash, commit] = data.papers;
    expect(settingNote(nash)).toBeNull();
    expect(settingNote(commit)).toContain(`${commit.modes} modes`);
    expect(settingNote(commit)).toContain(`first ${commit.leader_modes} modes`);
  });

  it("have a text and a table for every chart", () => {
    const charts = findings.filter((finding) => finding.chart !== undefined);
    expect(charts.length).toBeGreaterThanOrEqual(10);
    for (const finding of charts) {
      expect(summaryOf(finding.chart!).length).toBeGreaterThan(20);
      const table = tableOf(finding.chart!);
      expect(table.rows.length).toBeGreaterThan(0);
      expect(table.rows.every((row) => row.length === table.head.length)).toBe(true);
    }
  });

  it("say that the rod runs away where a chart has no number", () => {
    const schedules = findings.find((finding) => finding.name === "schedules")!;
    expect(summaryOf(schedules.chart!)).toContain("Announced plan, the rod is bumped once: runs away.");
  });
});
