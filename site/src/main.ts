// Entry of the Play page: the shared layout, the data of the rod, the tour.

import { onThemeChange, setUpLayout } from "./layout";
import { PlayModel, SOURCES } from "./models";
import { PlayPage } from "./play";
import { Tour } from "./tour";

const tour = new Tour();

/** Starts the tour on the first rod, which is the rod that the tour's first card describes. */
function startTour(): void {
  const first = document.getElementById(`rod-${SOURCES[0].key}`) as HTMLInputElement | null;
  if (first && !first.checked) first.click();
  tour.start();
}

/** Starts the tour when the address asks for it, as the links from other pages do. */
function startTourFromAddress(): void {
  if (window.location.hash !== "#tour") return;
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
  startTour();
}

async function load(): Promise<void> {
  const error = document.getElementById("load-error")!;
  let first: PlayModel;
  try {
    // The page opens on the first rod. The others are fetched when a visitor chooses them.
    first = await SOURCES[0].load();
  } catch {
    error.hidden = false;
    return;
  }
  error.hidden = true;
  const page = new PlayPage(SOURCES, first);
  onThemeChange(() => page.refresh());
}

setUpLayout("play", startTour);
document.getElementById("retry")!.addEventListener("click", () => void load());
window.addEventListener("hashchange", startTourFromAddress);
startTourFromAddress();
void load();
