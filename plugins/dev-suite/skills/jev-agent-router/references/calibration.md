# Calibration of the agent router

Measured 2026-12-18 on `jev-1.14.0` over the 32 agents installed that day (user, project and enabled-plugin agents, no exclusions). The method and the scoring tool are the skill router's: `jev-skill-router/scripts/calibrate.py sweep` replays saved replies offline; `scripts/calibrate_agents.py collect` makes the live requests and saves ids and scores only.

## Data

| File | Intents | Use |
|---|---|---|
| `calibration-set.json`, `calibration-raw.jsonl` | 43 (32 route, 6 plain, 5 unclear), split alternately into tune and held | tuning, then one look at the held half; ten intents were run twice |
| `calibration-set-fresh.json`, `calibration-raw-fresh.jsonl` | 24 (18 route, 3 plain, 3 unclear), written after the first sweep | out-of-sample check |

Labels were written before any request and not changed afterwards. They are the author's judgment of which agent suits the intent. The fresh set is a check, not a clean test: the same author wrote it after the first sweep, three of its intents revisit earlier topics (a front-end bundle, simplifying a function, coupled oscillators), and the candidate values and the adoption rule were fixed in working notes before the run, not recorded in the repository.

## What the skill router's thresholds did on agents

- **The choice was never wrong on a routable intent.** All 32 chose an acceptable agent (confidence 0.84 to 1.00), and the shortlist held it every time. No `ROUTE` was wrong or needless under any threshold tried.
- **One unclear request did pick an agent.** Record 42, "Review my quantum error-correction decoder implementation" (labelled `REVIEW`, no agent covers it), chose `dev-suite:quality-specialist` at confidence 0.55 and probability 0.64, with `needs_specialist` 0.84 and fit 0.76. Only the `confidence` (0.65) and `probability` (0.70) gates kept it at `REVIEW`. Either gate alone would hold it, so this shows the risk of relaxing both, not that 0.65 and 0.70 are the right values; leave them where they are.
- **The gates rejected correct choices.** At the skill router's `review` 0.60, 10 of 32 routable intents ended in `REVIEW`: 7 `clarification_required`, 3 `uncertain_need`. Clear delegations scored `needs_review` 0.60 to 0.76 (the highest, 0.76, on a repeat). Four of the five unclear intents answered `__review__` with `needs_review` 0.95 to 0.97, so that gate was not what stopped them; the fifth is record 42, with `needs_review` 0.24.
- **A repeat of ten intents** flipped two outcomes, both at `needs_review` 0.60 to 0.62.

## Change adopted: `review` 0.60 to 0.85

Tuning on the tune half proposed 0.75. Every value from 0.75 to 0.90 gave the same outcomes on all 67 intents, so the middle of that plateau, 0.85, is used: it is 0.09 above the highest score seen on a clear delegation and keeps the gate for the strongest signals.

| Set | Correct at 0.60 | Correct at 0.85 | Wrong or needless routes |
|---|---|---|---|
| Tune and held (43) | 33 | 40 | 0 and 0 |
| Fresh (24) | 21 | 23 | 0 and 0 |

On the fresh set the adoption rule (at least two more correct and no more wrong routes) was met. `route_agents.py` carries this as `AGENT_THRESHOLDS`; the other six thresholds are the skill router's. `--review` still overrides it.

## Not adopted

- **`need` 0.55 to 0.25.** It added one correct intent on each fresh set and two to three on the earlier ones, with no wrong route, but the fresh gain is below the two-intent rule, and the gap it relies on is narrow: plain questions scored at most 0.18 and the lowest correct delegation 0.28, against run-to-run differences of up to 0.13. The misses it recovers are `need` 0.28 to 0.51 on correct choices (a skill-description review, a motion review, a code simplification, a CI pipeline), and `__no_skill__` replies are stopped by a separate gate, so the gap is descriptive. The `need` gate has not caught a wrong choice in any recorded run. Try it again with intents built to make Jev choose wrongly.
- **`confidence`, `probability`, `margin`, `fit`.** No value changed an outcome on the routable intents. `confidence` and `probability` are the gates that held record 42, so they stay.

## Live experiments, 2026-12-18

Method, sets and data are in `../../jev-skill-router/references/experiments.md`; the agent results:

- **A reworded `need` question did not help agents.** Correct: tune 38 to 40, fresh 23 to 22, new set 24 to 23 (held-out minus two), so the agent wording is unchanged. The skill router adopted its own version.
- **The `pair` gate does nothing for agents, so it is off for them** (`pair` 0 in `AGENT_THRESHOLDS`). Agent descriptions do not overlap the way the skill hubs do: none of 91 intents had a correct choice held back by a split probability, and record 42 reaches a top-two mass of at most 0.74, short of the 0.90 that would open the gate.
- **One request for all 32 agents was worse.** 84 of 91 correct against 85 with two requests, a 91 KB request against 20 KB, and 303 ms against 312 ms on the 24 new intents.
- **`review_kind` matched the label on 12 of 12** `clarification_required` outcomes (ten unclear, two uncovered).
- **`record 42` still depends on the confidence and probability gates.** Splitting the review choice in two turned it into a needless `ROUTE`, so the split was not adopted.

## Limits

One model version, one catalogue, 67 intents labelled by the skill's author, routing accuracy only. The data holds one case where Jev picked an agent for a request no agent covers (record 42, held by `confidence` and `probability`) and none where it picked the wrong agent for a covered one, so what the other gates still protect against is not measured. Recalibrate after the agent catalogue or the model changes:

```bash
python3 scripts/calibrate_agents.py collect       # live: one request per intent, skips recorded ones
python3 <skill router>/scripts/calibrate.py sweep --set references/calibration-set.json --raw references/calibration-raw.jsonl
python3 <skill router>/scripts/calibrate.py compare --set references/calibration-set-fresh.json --candidate review=0.85 need=0.25
```

`compare` scores a whole set, fresh sets included, under fixed thresholds against the skill router's defaults; `sweep` tunes on the `tune` half and reports `tune` and `held` only. `collect` records nothing for a failed request and exits 1, and its default output file is named after `--set`.

## Re-check, 2026-12-24

Both sets were run again with the shipped thresholds on the 30 agents then installed, read from the repository working tree after the science-suite and research-suite agent descriptions were reworded: 40 of 43 and 23 of 24 correct, the same as above, with no wrong or needless route and an acceptable agent on every shortlist. The four misses are correct choices stopped by the `need` gate (0.28 to 0.51). Nothing was changed, and the recorded replies are still those of 2026-12-18.

Run once more the same day, after the dev-suite agents lost their unusable tools and six descriptions were shortened: 39 of 43 and 22 of 24, one intent fewer on each set, still with no wrong or needless route and an acceptable agent on every shortlist. All six misses are correct choices that ended in `REVIEW`. These replies are not recorded either.
