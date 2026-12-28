// The numbers behind the sentences of the About page, read from its data
// file, and the facts that the fixed sentences of the page rely on.

/** Blue's bill, then Orange's. */
export type Bills = [number, number];

export interface RuleFound {
  blue: number;
  orange: number;
  used_on_the_page: boolean;
  /** Number of starting points of the search that ended at this rule. */
  starts: number;
}

export interface AboutData {
  modes: number;
  weights: string;
  ensemble_exponent: number;
  leader_modes: number;
  /** Bills averaged over random starting shapes. */
  average_bills: { team: Bills; rivals: Bills; committed: Bills };
  /** Every locally best rule that the search found for Blue. */
  rules_found: RuleFound[];
  starts: number;
  /** Bills from each preset shape under each set of rules; null where the rod runs away. */
  preset_bills: Record<string, Record<string, Bills | null>>;
}

export interface AboutSummary {
  team: Bills;
  rivals: Bills;
  committed: Bills;
  /** Relative change of each bill from Rivals to "Blue commits to a rule". */
  blueChange: number;
  orangeChange: number;
  /** The rule with the lowest average bill for Blue among those the search found. */
  best: RuleFound;
  /** Bills from the two preset shapes that the page quotes, as rivals and under Blue's rule. */
  oneHump: { rivals: Bills; committed: Bills };
  twoHumps: { rivals: Bills; committed: Bills };
}

function presetPair(data: AboutData, shape: string): { rivals: Bills; committed: Bills } {
  const rivals = data.preset_bills.rivals[shape];
  const committed = data.preset_bills.committed[shape];
  if (!rivals || !committed) throw new Error("bills of a preset shape are missing");
  return { rivals, committed };
}

export function summarize(data: AboutData): AboutSummary {
  const { team, rivals, committed } = data.average_bills;
  const best = data.rules_found.reduce((lowest, rule) => (rule.blue < lowest.blue ? rule : lowest));
  return {
    team,
    rivals,
    committed,
    blueChange: (committed[0] - rivals[0]) / rivals[0],
    orangeChange: (committed[1] - rivals[1]) / rivals[1],
    best,
    oneHump: presetPair(data, "one-hump"),
    twoHumps: presetPair(data, "two-humps"),
  };
}

/**
 * The facts that the fixed sentences of the About page and of the Play page
 * state. Each must be true for the text to be true.
 */
export function storyFacts(data: AboutData): Record<string, boolean> {
  const s = summarize(data);
  const used = data.rules_found.filter((rule) => rule.used_on_the_page);
  return {
    "Blue pays less under its rule than as a rival": s.committed[0] < s.rivals[0],
    "Orange pays more under Blue's rule than as a rival": s.committed[1] > s.rivals[1],
    "both changes are a few percent at most": Math.abs(s.blueChange) < 0.05 && Math.abs(s.orangeChange) < 0.05,
    "rivals together pay more than a team": s.rivals[0] + s.rivals[1] > s.team[0] + s.team[1],
    "exactly one rule found is the one used on the page": used.length === 1,
    "the rule on the page gives the average bills shown": used.length === 1 && Math.abs(used[0].blue - s.committed[0]) < 1e-6 * s.committed[0],
    "the search finds a rule that is better for Blue": s.best.blue < s.committed[0],
    "that rule costs Orange more than playing as a rival": s.best.orange > s.rivals[1],
    "from one hump Blue's rule does not cost Blue more than playing as a rival": s.oneHump.committed[0] <= s.oneHump.rivals[0],
    "from two humps Blue's rule costs Blue more than playing as a rival": s.twoHumps.committed[0] > s.twoHumps.rivals[0],
  };
}
