// Entry of the Results page: the findings of the two papers from one data
// file, each with its status, its chart and the numbers of the chart.

import { mountChart } from "./charts";
import { setUpLayout } from "./layout";
import { PAPERS } from "./links";
import { element, loadData } from "./page";
import { Finding, findingText, findingTitle, PaperFindings, ResultsData, settingNote } from "./results-facts";

function statusLine(finding: Finding): HTMLParagraphElement {
  const line = document.createElement("p");
  line.className = "status-line";
  line.append("Status of this statement: ");
  const word = document.createElement("strong");
  word.textContent = finding.status;
  line.append(word, ".");
  return line;
}

function buildFinding(finding: Finding): HTMLElement {
  const article = document.createElement("article");
  article.className = "finding";
  article.id = `finding-${finding.name}`;
  const title = document.createElement("h3");
  const heading = findingTitle(finding.name);
  title.textContent = heading;
  const status = document.createElement("p");
  status.className = `status ${finding.status}`;
  status.textContent = finding.status;
  const text = document.createElement("p");
  text.className = "finding-text";
  text.textContent = findingText(finding);
  article.append(title, status, text);

  if (finding.chart && finding.caption && finding.look) {
    const caption = document.createElement("p");
    caption.className = "chart-caption";
    caption.textContent = finding.caption;
    const look = document.createElement("p");
    look.className = "look";
    const lead = document.createElement("strong");
    lead.textContent = "What to look at. ";
    look.append(lead, finding.look);
    const holder = document.createElement("div");
    article.append(caption, look, holder);
    mountChart(holder, finding.chart, { name: `${heading}: ${finding.caption}`, expander: "Details", extra: () => [statusLine(finding)] });
  } else {
    // A finding without a chart still has its expander with the status of the statement.
    const details = document.createElement("details");
    details.className = "chart-details";
    const summary = document.createElement("summary");
    summary.textContent = "Details";
    const hidden = document.createElement("span");
    hidden.className = "visually-hidden";
    hidden.textContent = `: ${heading}`;
    summary.append(hidden);
    const note = document.createElement("p");
    note.textContent =
      finding.status === "proved"
        ? "This statement holds for a whole class of games, so there is no chart and no table of numbers for it. The paper has the proof."
        : "There is no chart for this statement. The paper has the numbers behind it.";
    details.append(summary, statusLine(finding), note);
    article.append(details);
  }
  return article;
}

function buildPaper(paper: PaperFindings): HTMLElement {
  const source = PAPERS.find((entry) => entry.key === paper.key)!;
  const section = document.createElement("section");
  section.id = `paper-${paper.key}`;
  section.setAttribute("aria-labelledby", `paper-${paper.key}-title`);
  const title = document.createElement("h2");
  title.id = `paper-${paper.key}-title`;
  title.textContent = source.title;
  const link = document.createElement("a");
  link.id = `pdf-${paper.key}`;
  link.href = source.href;
  link.textContent = "Read the paper (PDF)";
  const hidden = document.createElement("span");
  hidden.className = "visually-hidden";
  hidden.textContent = `: ${source.title}`;
  link.append(hidden);
  const linkLine = document.createElement("p");
  linkLine.append(link);
  section.append(title, linkLine);
  const note = settingNote(paper);
  if (note) {
    const line = document.createElement("p");
    line.textContent = note;
    section.append(line);
  }
  return section;
}

function show(data: ResultsData): void {
  // The page is shown first, so that each chart is drawn at the width it has on the page.
  element("content").hidden = false;
  const papers = element("papers");
  papers.replaceChildren();
  for (const paper of data.papers) {
    const section = buildPaper(paper);
    papers.append(section);
    for (const finding of paper.findings) section.append(buildFinding(finding));
  }
}

setUpLayout("results");
loadData<ResultsData>("results.json", show);
