// Addresses of the repository, its documentation pages and the two papers.

export const REPOSITORY = "https://github.com/eigenreza/pde-feedback-games";

export type DocName =
  | "setting"
  | "solution-concepts"
  | "linear-quadratic"
  | "value-functions"
  | "evaluation"
  | "site"
  | "reproduction";

export const DOC_TITLES: Record<DocName, string> = {
  setting: "The setting",
  "solution-concepts": "The solution concepts",
  "linear-quadratic": "The linear-quadratic computations",
  "value-functions": "Value functions",
  evaluation: "How results are evaluated",
  site: "What this site computes",
  reproduction: "How to reproduce everything",
};

export function docAddress(name: DocName): string {
  return `${REPOSITORY}/blob/main/docs/${name}.md`;
}

export const PAPERS: { key: "nash" | "commit"; title: string; href: string }[] = [
  {
    key: "nash",
    title:
      "Taylor expansions of feedback Nash equilibria near a linear-quadratic equilibrium",
    href: `${REPOSITORY}/blob/main/paper/feedback-nash.pdf`,
  },
  {
    key: "commit",
    title: "A leader that commits to a feedback law: what the leader gains and what the follower pays",
    href: `${REPOSITORY}/blob/main/paper/committed-feedback.pdf`,
  },
];

/** A link that names a documentation page. */
export function docLink(name: DocName, text: string = DOC_TITLES[name]): HTMLAnchorElement {
  const anchor = document.createElement("a");
  anchor.href = docAddress(name);
  anchor.textContent = text;
  return anchor;
}

/** A list with one link per paper, each named by its title. */
export function paperList(): HTMLUListElement {
  const list = document.createElement("ul");
  for (const paper of PAPERS) {
    const item = document.createElement("li");
    const anchor = document.createElement("a");
    anchor.href = paper.href;
    anchor.textContent = paper.title;
    item.append(anchor);
    list.append(item);
  }
  return list;
}
