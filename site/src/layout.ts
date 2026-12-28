// What every page shares: the header, the footer, the theme and the
// invitation to the tour. Each page has an empty header and footer element
// that this module fills.

import { REPOSITORY } from "./links";

export type PageKey = "play" | "compare" | "method" | "results" | "about";

export const PAGES: { key: PageKey; label: string; href: string }[] = [
  { key: "play", label: "Play", href: "./" },
  { key: "compare", label: "Compare", href: "./compare.html" },
  { key: "method", label: "How it is computed", href: "./how-it-is-computed.html" },
  { key: "results", label: "Results", href: "./results.html" },
  { key: "about", label: "About", href: "./about.html" },
];

/** Address that opens the Play page and starts the tour there. */
export const TOUR_ADDRESS = "./#tour";

const THEME_STORE = "pde-feedback-games.theme";
const TOUR_STORE = "pde-feedback-games.tour";

const ICON_SUN =
  '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="4.2" fill="currentColor"/><g stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/></g></svg>';
const ICON_MOON =
  '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z" fill="currentColor"/></svg>';
const ICON_CODE =
  '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false"><path d="M8.5 6.5 3 12l5.5 5.5M15.5 6.5 21 12l-5.5 5.5M13.5 4.5l-3 15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** Reads a stored setting. A browser that refuses storage counts as having none. */
function recall(name: string): string | null {
  try {
    return window.localStorage.getItem(name);
  } catch {
    return null;
  }
}

function remember(name: string, value: string): void {
  try {
    window.localStorage.setItem(name, value);
  } catch {
    // Without storage the setting lasts for this page view only.
  }
}

export function isLight(): boolean {
  return document.documentElement.dataset.theme === "light";
}

const themeListeners: (() => void)[] = [];

/** Registers a function to call after the theme changed, for drawings that read colors. */
export function onThemeChange(listener: () => void): void {
  themeListeners.push(listener);
}

function setUpTheme(toggle: HTMLButtonElement): void {
  const system = window.matchMedia("(prefers-color-scheme: light)");
  const apply = (light: boolean) => {
    document.documentElement.dataset.theme = light ? "light" : "dark";
    toggle.innerHTML = light ? ICON_MOON : ICON_SUN;
    const name = light ? "Switch to the dark theme" : "Switch to the light theme";
    toggle.setAttribute("aria-label", name);
    toggle.title = name;
    for (const listener of themeListeners) listener();
  };
  const stored = recall(THEME_STORE);
  apply(stored === "light" || stored === "dark" ? stored === "light" : system.matches);
  // The system setting is followed until the visitor has chosen a theme.
  system.addEventListener("change", (event) => {
    if (recall(THEME_STORE) === null) apply(event.matches);
  });
  toggle.addEventListener("click", () => {
    const light = !isLight();
    remember(THEME_STORE, light ? "light" : "dark");
    apply(light);
  });
}

function link(href: string, text: string): HTMLAnchorElement {
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.textContent = text;
  return anchor;
}

function buildHeader(header: HTMLElement, current: PageKey): { tour: HTMLElement; theme: HTMLButtonElement } {
  const name = document.createElement("span");
  name.className = "site-name";
  name.textContent = "pde-feedback-games";

  const nav = document.createElement("nav");
  nav.setAttribute("aria-label", "Pages");
  for (const page of PAGES) {
    const anchor = link(page.href, page.label);
    anchor.id = `nav-${page.key}`;
    if (page.key === current) anchor.setAttribute("aria-current", "page");
    nav.append(anchor);
  }

  // On the Play page the tour starts in place. From other pages it is a link to the Play page.
  let tour: HTMLElement;
  if (current === "play") {
    tour = document.createElement("button");
    (tour as HTMLButtonElement).type = "button";
  } else {
    tour = link(TOUR_ADDRESS, "");
  }
  tour.id = "tour-start";
  tour.className = "button quiet";
  tour.textContent = "Take the tour";

  const theme = document.createElement("button");
  theme.type = "button";
  theme.id = "theme-toggle";
  theme.className = "icon";

  const repository = link(REPOSITORY, "");
  repository.id = "repository-link";
  repository.className = "icon";
  repository.innerHTML = ICON_CODE;
  repository.setAttribute("aria-label", "Repository on GitHub");
  repository.title = "Repository on GitHub";

  const tools = document.createElement("div");
  tools.className = "header-tools";
  tools.append(tour, theme, repository);
  header.replaceChildren(name, nav, tools);
  return { tour, theme };
}

function buildFooter(footer: HTMLElement): void {
  const author = document.createElement("span");
  author.textContent = "Developed by Reza Azad Gholami";
  footer.replaceChildren(author, link(REPOSITORY, "Repository"), link("./about.html#sources", "Sources and licenses"));
}

/** Whether the visitor has already answered the invitation or taken the tour. */
function tourKnown(): boolean {
  return recall(TOUR_STORE) !== null;
}

/** Records that the invitation needs no second showing, and removes it if it is on the page. */
export function settleTourInvitation(): void {
  remember(TOUR_STORE, "seen");
  document.getElementById("tour-invitation")?.remove();
}

/**
 * Shows a small invitation to the tour to a visitor who has not answered one.
 * It sits in a corner and does not cover the controls of the page.
 */
function inviteToTour(header: HTMLElement, start: () => void): void {
  if (tourKnown()) return;
  const box = document.createElement("aside");
  box.id = "tour-invitation";
  box.className = "invitation";
  box.setAttribute("aria-label", "Tour");
  const text = document.createElement("p");
  text.textContent = "A short tour shows what to try first.";
  const accept = document.createElement("button");
  accept.type = "button";
  accept.id = "invitation-start";
  accept.className = "primary";
  accept.textContent = "Start the tour";
  const decline = document.createElement("button");
  decline.type = "button";
  decline.id = "invitation-close";
  decline.textContent = "No thanks";
  accept.addEventListener("click", () => {
    settleTourInvitation();
    start();
  });
  decline.addEventListener("click", () => settleTourInvitation());
  const buttons = document.createElement("div");
  buttons.className = "invitation-buttons";
  buttons.append(accept, decline);
  box.append(text, buttons);
  header.after(box);
}

/**
 * Fills the header and the footer of a page and sets up the theme.
 * `startTour` starts the tour on a page that has one. Without it, the tour
 * controls lead to the Play page.
 */
export function setUpLayout(current: PageKey, startTour?: () => void): void {
  const header = document.getElementById("site-header")!;
  const { tour, theme } = buildHeader(header, current);
  buildFooter(document.getElementById("site-footer")!);
  setUpTheme(theme);
  const start = startTour ?? (() => window.location.assign(TOUR_ADDRESS));
  if (startTour) {
    tour.addEventListener("click", () => {
      settleTourInvitation();
      startTour();
    });
  } else {
    tour.addEventListener("click", () => settleTourInvitation());
  }
  inviteToTour(header, start);
}
