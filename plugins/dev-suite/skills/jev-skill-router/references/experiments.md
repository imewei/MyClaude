# Live experiments on both routers, 2026-12-18

Five open questions from a read-only review of the routers were each tested with live requests (about 1,700 in all), one change per arm, on `jev-1.14.0`. The rule was fixed before any arm ran: adopt a change only if it gains at least two correct intents on held-out intents, with no extra wrong or needless `ROUTE`. The three adoptions below are proposals for review, not settled. Everything here is routing accuracy on author-labelled intents, not whether the task then went better.

## Method

- **Fresh baseline.** Every set was collected again on today's catalogue (112 skills, 32 agents) with `calibrate.py collect`. The bundled `calibration-raw*.jsonl` files were not reused: they came from 109 skills.
- **One change per arm.** `scripts/experiments.py` rebuilds the shipped final request with a fake transport, so the wording is the shipped wording, then changes one thing and sends it on the shortlist the baseline saved. That removes first-stage variance from the comparison.
- **Noise floor.** The unchanged request, sent again (`control`), flipped at most one outcome per set against the baseline. A change that moves fewer intents than that is noise.
- **Sets.** The tune and fresh sets of each router, and sets written for this round before any reply was seen: `calibration-set-exp.json` (skills 32, agents 24; the REVIEW intents carry a `kind` of `unclear` or `uncovered`) and `calibration-set-dup.json` (16 skill intents that fall between near-duplicate skills) and `calibration-set-neighbours.json` (12 intents between related skills that are not interchangeable, one accepted skill each). The `exp` set was written knowing the failure categories it probes, so it shows the direction of a change more than its size.
- **Data.** `references/experiments/replies.tar.gz` in each router holds every reply (ids and scores only), including the final runs of the shipped code on the `exp` and `dup` sets (`final-*`) and the neighbours set. Unpack it in place to replay offline: `tar xzf replies.tar.gz`. The `control` and `need` arms were run before the new `need` wording was adopted, so today's `control` would equal that `need` arm. The bundled `calibration-raw.jsonl` and `calibration-raw-fresh.jsonl` were collected again with the shipped code.

Baseline at the shipped thresholds, correct of total: skill tune 56/70, fresh 20/25, exp 23/32; agent tune 39/43, fresh 22/24, exp 24/24.

## Results

| # | Question | Result | Decision |
|---|---|---|---|
| 1 | Do descriptions cut at 300 characters hide the right skill? | Not reproduced. At 300 characters an acceptable skill is in the top 3 for 83 of 84 routable intents (84 of 84 in the top 5); at 800, 84 of 84 (top 3). | Keep 300 |
| 2 | Does rewording the `need` question help? | Skills: yes. Agents: no. | Adopt for skills |
| 3 | Can `__review__` separate an unclear goal from work no candidate covers? | Yes, but as a choice it moves other outcomes. `needs_review` already separates the two. | Add `review_kind`, no new choice |
| 4 | Do near-duplicate skills split the probability? | Yes, for skills only. | Adopt a pair gate |
| 5 | Would one request beat two for a small catalogue? | No. | Keep two requests |

### 1. Shortlist misses

The two intents that missed the shortlist in the bundled data (`graphify`, `performance-optimization`) now rank first at probability 1.0. The bundled run had 109 eligible skills and today's has 112, so the cause was most likely a catalogue difference; that is not verified. The one top-3 miss now (a Herdr "request to pull request" intent, rank 5) is within the noise floor. Longer descriptions raise the first-stage request from 34 KB to 51 KB for the same recall, so nothing changed.

### 2. The `need` question

The shipped wording rated one-line edits as specialised work (a rename, a typo, a blank line scored 0.72 to 0.88) and rated derivations and diagnoses as ordinary replies (0.15 to 0.42). The reworded question moved all of the six short edits to 0.04 to 0.06 and all of the five derive or diagnose intents to 0.74 to 0.97.

| Correct | Tune | Fresh | New (`exp`) |
|---|---|---|---|
| Skills, control | 57/70 | 20/25 | 24/32 |
| Skills, reworded `need` | 57/70 | 22/25 | 27/32 |
| Agents, control | 38/43 | 23/24 | 24/24 |
| Agents, reworded `need` | 40/43 | 22/24 | 23/24 |

Skills gain 5 on the fresh and new sets with no wrong or needless route, but the evidence is weaker than that: the fresh set's failures had been read before the wording was written (one of them, a typo fix, is among the gains), and one fresh gain (intent 7) flipped in another arm too, so it is noise. The clean gain is the new set's three, and the shipped-code run below repeats it (fresh 23, exp 27). On the tune set it gains three and loses three: a QML component (need 0.84 to 0.41) and a pull-request description (0.76 to 0.43) now read as direct work, and a Postgres-and-Redis intent flipped with its need unchanged (0.96 to 0.95). Agents lose two on the same intents, so the agent wording is unchanged.

### 3. Unclear against uncovered

Splitting the review choice in two labelled all 34 `REVIEW` intents correctly (23 unclear, 11 uncovered), but it also changed outcomes: on the agent tune set it turned the REVIEW-labelled "quantum error-correction decoder" intent into a needless `ROUTE`. The answer the router already collects does the same job without moving anything: `needs_review` was 0.82 to 0.98 on the unclear intents and 0.12 to 0.67 on the uncovered ones, with no overlap. The result now carries `review_kind` (`unclear` at 0.75 or above, else `uncovered`) when the reason is `clarification_required`. It matched the label on 32 of 32 such outcomes (skills 20, agents 12). Four routable skill intents also ended there as `uncovered`, so `uncovered` means no candidate was chosen, not that none exists.

### 4. Near-duplicate skills

Eight of 84 routable skill intents had the right choice held back by the confidence or probability gate; in six the runner-up was also an acceptable skill (`simulation-and-hpc` and `advanced-simulations`, `skill-development` and `skill-creator`). Only two of the eight also failed the margin, so a margin-only bypass recovers nothing. The agent router had none.

The `pair` gate (default 0.90) skips the confidence, probability and margin gates when the chosen skill and the next one together carry that much probability and the next one's fit is at least `fit`. The need, fit and review gates still apply. The rule was built from the eight misses, so the 16 intents of `calibration-set-dup.json` were written to test it: 5 of 16 routed before and 8 of 16 after, none wrongly. On 12 intents between related skills that are not interchangeable (`calibration-set-neighbours.json`) it changed one outcome, the JWT-authentication request (`data-and-security` 0.69 against `dev-hub` 0.30), correctly: 7 of 12 routed with the gate against 6 without, none wrongly. Replaying the older bundled replies with it on changes five outcomes, all correct, and none in the agent files. On the earlier skill replies it gains three more (tune 2, fresh 1), and it changes no agent outcome, so it is off for agents (record 42 reaches a top-two mass of at most 0.74). With the reworded `need`, skills score tune 59/70, fresh 23/25, exp 27/32, against 57, 20 and 24 for the control: eight more correct of 127, none of them wrong or needless.

### 5. One request instead of two

With the agent catalogue in a single request (`--shortlist 32`), 84 of 91 intents were correct against 85 with two requests; the request grew from 20 KB to 91 KB, and on the 24 new intents it took 303 ms against 312 ms. The saving is one request, which the larger payload cancels. Not run on skills: 112 full descriptions and 112 fit questions would be larger still.

## Check of the shipped code

After the changes were in `route.py`, the unmodified router was run live on the skill sets: tune 60 of 70 (32 of 35 and 28 of 35 on the two halves), fresh 23 of 25, exp 27 of 32, dup 9 of 16 (the replay predicted 23, 27 and 8), with no wrong or needless `ROUTE` beyond the one in the tune set that the `pair` gate does not affect. The agent router was not re-run live: replaying its saved replies through the new `decide()` changes no outcome.

## Limits

One model version, one catalogue, one run per arm, and a noise floor of about one flipped outcome per set. All labels were written by the author of the skills, and the new sets were written knowing what they would test. The `pair` default and the `review_kind` cut came from the same data that motivated them; the dup and neighbours sets were written after the rule was fixed. Across all of it Jev's first choice was almost never wrong, so "no wrong route" mostly reflects that: the confidence, probability and margin gates that `pair` bypasses protect against a wrong first choice, and no set here exercises that. `pair` is bounded (the top two must carry 0.90 together and the second must fit at least 0.25), but its protection is untested. `review_kind` is a rule of thumb: a request for two tasks ("plan, build and ship") can read `uncovered` at `needs_review` 0.60, which is why the guidance for `uncovered` still asks the user when two candidates each cover part of it. Recalibrate after a large change to the installed skills or the model.

Reproduce an arm (live; the API key comes from the environment):

```bash
python3 scripts/experiments.py arm --router skill --set references/calibration-set-fresh.json \
  --base references/experiments/base-fresh.jsonl --arm control --out references/experiments/control-fresh.jsonl
python3 scripts/experiments.py report --router skill --set references/calibration-set-fresh.json \
  --base references/experiments/base-fresh.jsonl --arm control=references/experiments/control-fresh.jsonl
```
