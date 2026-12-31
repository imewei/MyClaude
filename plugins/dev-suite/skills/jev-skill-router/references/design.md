# Design, defaults and limits

Read this before changing thresholds or batch sizes, measuring accuracy, or automating the router.

## The Jev API as used here

Checked against `https://api.typesafe.ai/openapi.json` on 2026-12-13. One live `route` call was made on 2026-12-13 (109 skills, 2 requests, 424 ms, answered by `jev-1.14.0`); both replies passed validation.

- `POST https://api.typesafe.ai/v1/systemone`, header `Authorization: Bearer $TYPESAFE_API_KEY`.
- Body: `model`, `state` (here `{"request": "<intent>"}`), `questions` (an object keyed by names of our choosing).
- A **Choice** question is `{"type": "choice", "instructions": ..., "criteria": {option: description}}`, with at most 255 options. Its answer has `choice`, `confidence` and `probabilities` (one per option, summing to 1).
- A **Noul** question is `{"type": "noul", "instructions": ...}`. Its answer has `noul`, a probability from 0 to 1 that the statement holds.
- Questions in one request are answered independently, so a question that depends on an earlier answer needs a second request. That is why there are two round trips.
- Input tokens are billed; the docs say output tokens are free. The spec documents no rate limit, payload limit or maximum number of questions.
- `GET /v1/models` lists model names and needs the key. The default here is `jev-latest`; pin one with `--model` or `TYPESAFE_MODEL` when results must be reproducible. The reply's `model` field says which model answered.

## Pipeline

| Step | Where | What happens |
|---|---|---|
| Gate | local | Empty or pure-acknowledgement text is `NO_SKILL`. Text over 2,000 characters, or matching a credential pattern, is `UNAVAILABLE` and nothing is sent. |
| Catalog | local | Eligible skills are listed and sorted by id. Each gets an opaque option key (`c0`, `c1`, ...), so ids with punctuation or duplicate names cannot collide. |
| Rank | Jev, one request per batch of 120, in parallel | A Choice over the batch plus a "no match" option. The top 3 of each batch are kept. Skipped when the catalog has 3 skills or fewer. |
| Verify | Jev, one request | A Choice over the shortlist plus "no skill" and "review", two Nouls (is a specialist workflow needed, is clarification needed), and one fit Noul per candidate. Candidates are shown with their full description and the first 700 characters of the skill body. |
| Decide | local | The policy below. |

Choice probabilities only compare inside one request, so batches are never merged into one global ranking: each batch keeps its own best, and the fit Nouls, which are absolute, compare candidates across batches.

Requests per routed call: `ceil(eligible / 120) + 1`.

## Decision policy and thresholds

Evaluated in this order on the verify request. The values are the shipped defaults (see Calibration for how they differ from policy 1.1); the agent router uses `needs_review` 0.85 and has no `pair` exception:

| Condition | Outcome | `reason` |
|---|---|---|
| choice is "review", or `needs_review` ≥ 0.60 | `REVIEW` | `clarification_required` |
| confidence < 0.65, or top probability < 0.70, or lead over the runner-up < 0.20, unless the chosen skill and the next skill carry ≥ 0.90 together and the next one's fit is ≥ 0.25 | `REVIEW` | `low_confidence` |
| choice is "no skill" and `needs_skill` ≤ 0.30 | `NO_SKILL` | `generalist_suffices` |
| choice is "no skill" and `needs_skill` > 0.30 | `REVIEW` | `inconsistent_need` |
| `needs_skill` < 0.55 | `REVIEW` | `uncertain_need` |
| the chosen skill's fit < 0.25 | `REVIEW` | `poor_candidate_fit` |
| otherwise | `ROUTE` | `confident_match`, or `close_pair_match` when the exception above applied |

When the reason is `clarification_required`, the result also carries `review_kind`: `unclear` when `needs_review` is ≥ 0.75 (ask the user), else `uncovered` (the goal is clear and no candidate was chosen).

The question wording, the order of the gates and the starting thresholds come from one source, jev-agent-skill-router policy 1.1, because a threshold only means something with the wording it was tuned on. Three things differ since 2026-12-18 (`experiments.md`): the `need` question is reworded, the `pair` exception was added (0 turns it off; the agent router sets 0, and `calibrate.py sweep` never tunes it), and `review_kind` is reported. Each threshold is a flag (`--confidence`, `--probability`, `--margin`, `--need`, `--no-skill`, `--review`, `--fit`, `--pair`), as are `--batch` and `--shortlist`.

## Calibration

Three defaults were retuned on 2026-12-13 with `scripts/calibrate.py`; the other four are unchanged.

| Threshold | Policy 1.1 | Now |
|---|---|---|
| `need` | 0.70 | 0.55 |
| `review` | 0.50 | 0.60 |
| `fit` | 0.65 | 0.25 |

Setup: 60 synthetic intents (`calibration-set.json`: 38 that should route, each with a set of acceptable skills; 12 plain questions; 10 unclear or uncovered requests), split 30/30 into tuning and held-out halves before any request. One live route each on `jev-1.14.0` over a 111-skill catalogue (`calibration-raw.jsonl`: ids and scores only). Tuning replayed the saved replies offline, one threshold at a time, on the tuning half; a wrong or needless `ROUTE` cost three times a missed one.

| | Correct, before | Correct, after | Wrong or needless routes |
|---|---|---|---|
| Tuning half (30) | 18 | 26 | 0 before, 0 after |
| Held-out half (30) | 17 | 21 | 0 before, 0 after |

What it showed:

- **Stage 1 kept an acceptable skill in the shortlist for all 38 routable intents.** Batches of 120 with a shortlist of 3 lost none.
- **The choice was never wrong; the gates rejected correct choices.** Every miss before tuning was a `REVIEW` on a skill in the acceptable set. The fit score was the main cause: correct choices scored from 0.16 to 0.96, and hub skills, whose excerpt is a routing table, scored lowest.
- **`fit` is therefore weak evidence here.** 0.25 is the smallest change that helped on the tuning half. The set contains no case where Jev chose a wrong skill, so nothing measured shows what the fit gate still protects against.
- **Scores move between runs.** Five intents run twice differed by 0.03 to 0.08 per score, so read a threshold to the nearest 0.05 and expect outcomes near a threshold to flip.
- **Near-duplicate skills split the probability.** With five code-review skills installed, the best one got 0.54 and the request stayed `REVIEW` (`low_confidence`). That is the remaining main cause of misses; `--exclude` the duplicates not wanted.
- **Excluding the duplicates fixes that request and little else.** A second run of all 60 intents with four of the five code-review skills excluded (`calibration-raw-exclude.jsonl`, 107 skills, thresholds unchanged) scored 48 of 60 against 47. The code-review request went from probability 0.54 (`REVIEW`) to 0.79 (`ROUTE`). Two unrelated requests also changed outcome, one each way, which is the run-to-run variation above. That exclusion is now the default (see Which skills are eligible). The remaining misses are hub and sub-hub pairs splitting the probability, `need` under 0.55 on science requests, and `needs_review` over 0.60.

Re-measured on 2026-12-13, after `two-brain-flow` was added and `herdr-flow` became `three-brain-flow`. `calibration-raw.jsonl` now holds this run: 64 intents (the 60 above plus four that ask for one of the two flow skills), 108 skills, thresholds unchanged. The numbers above come from the earlier run, which is in git history; `calibration-raw-exclude.jsonl` is still that earlier run with the skill id renamed in place.

- **Result:** 26 of 32 correct on the tuning half and 22 of 32 on the held-out half, with no wrong or needless `ROUTE`. The shortlist held an acceptable skill for all 42 routable intents.
- **The two flows were not confused.** All four new intents chose the right flow, at 0.92 to 0.99. Two were `REVIEW` on the first run because `needs_review` was exactly 0.60, and `ROUTE` when repeated (0.55 and 0.48).
- **First wrong first choice in the set.** "Get a second opinion from Codex and agy on this diff in Herdr GUI" chose `three-brain-flow` (0.64, and 0.60 when repeated) over the labelled `two-brain-gui`, which it chose at 0.98 in the earlier run. The confidence gate held it at `REVIEW`. The request names `agy`, which no installed review skill uses, so the label is debatable.
- **Ten intents were run twice** (run 1 in the file). Scores differed by up to 0.12 and two outcomes changed, both the `needs_review` cases above.
- **A sweep on this run proposes `review` 0.65 and `fit` 0.20** (two more correct on the tuning half, one on the held-out half). That is within the run-to-run variation, so the defaults were left alone.

Re-measured on 2026-12-14, after six commands became skills (`docs`, `eng-feature-dev`, `fix-commit-errors`, `md-sim`, `benchmark`, `lit-review`) and five hub descriptions changed. `calibration-raw.jsonl` now holds this run: the same 64 intents, 113 skills, thresholds unchanged. The catalogue was the repository working tree, read through a temporary config directory, not an installed release.

- **Result:** 27 of 32 correct on the tuning half and 24 of 32 on the held-out half, with no wrong or needless `ROUTE`. The shortlist held an acceptable skill for all 42 routable intents.
- **One label changed.** "Set up a GROMACS molecular dynamics simulation of a solvated protein" now chooses `science-suite:md-sim`, a candidate only since the conversion. It was added to that intent's acceptable skills; without it this is the run's one wrong `ROUTE`.
- **The same ten intents were run twice.** No outcome changed between the two runs.
- **A sweep on this run proposes the same `review` 0.65 and `fit` 0.20** as the last one, so the defaults were left alone again.
- **Label corrected after this run.** `three-brain-gui` was restored, so "Get a second opinion from Codex and agy on this diff" now accepts it instead of `two-brain-gui`. The run did not have that skill in its catalogue: replayed against the new label, shortlist recall is 41 of 42 and the correct counts above are unchanged. Not re-measured.

Re-measured on 2026-12-18, after the six `herdr-*` skills replaced the six `three-brain-*` and `two-brain-*` skills. `calibration-raw.jsonl` now holds this run, collected fresh: 70 intents (the 64 above, with five relabelled, plus six for the `herdr-*` skills), 109 skills, model `jev-1.14.0`, thresholds unchanged. The catalogue was the repository working tree read through a temporary config directory (the installed plugin was still the older release). Five intents that named a removed skill as acceptable were relabelled to `herdr-review` (37) and to `herdr-plan` or `herdr-build` (60 to 63); no label was changed after seeing a result.
- **Result:** 31 of 35 correct on the tuning half and 26 of 35 on the held-out half, with no wrong or needless `ROUTE`. The shortlist held an acceptable skill for 46 of 48 routable intents.
- **The `herdr-*` intents (11):** nine routed to an accepted skill (0.74 to 1.00). Two ended in `REVIEW`: both ask to "plan, build and ship" in one request, and with no all-in-one skill left the router asks which of `herdr-plan` and `herdr-build` is wanted (60: `clarification_required`; 63: `herdr-build` at 0.47, `low_confidence`). That is the intended behaviour, so the labels were left alone.
- **The same ten intents were run twice.** No outcome or chosen skill changed; scores differed by up to 0.13.
- **A sweep on this run proposes `confidence` 0.60 instead of 0.65** (one more correct on the tuning half, none on the held-out half). That is within the run-to-run variation, so the defaults were left alone.
- The 2026-12-13 and 2026-12-14 numbers above describe the catalogue of those dates, which held the removed skills; `calibration-raw-exclude.jsonl` is still the earlier run.
Live experiments on 2026-12-18 changed the `need` wording and added the `pair` gate and `review_kind`; they are in `experiments.md`. `calibration-raw.jsonl` and `calibration-raw-fresh.jsonl` were then collected again with the shipped code on 112 skills (the paragraphs above describe the earlier runs, which are in git history). Shortlist recall is 48 of 48. At the shipped thresholds the tuning half scores 32 of 35 and the held-out half 28 of 35, with one wrong `ROUTE` (a JAX NaN request routed to `dev-workflows`, whose description covers NaN debugging; the same with the `pair` gate off). A sweep proposes only `need` 0.40, one more correct on each half, below the two-intent rule. The 46 of 48 figure above was not reproduced. With the `pair` exception, the "plan, build and ship" intents read differently: 60 is now `clarification_required` with `review_kind` `uncovered` (`needs_review` is exactly 0.60), so the caller asks which of `herdr-plan` and `herdr-build` is wanted because two candidates each cover part of the request.

Out-of-sample check on 2026-12-18, run to see whether any threshold change was worth making. `calibration-set-fresh.json` holds 25 intents written after the sweeps above (20 route, 3 plain, 2 unclear) and `calibration-raw-fresh.jsonl` their replies, one live request each on `jev-1.14.0` over 112 skills. The candidates and the rule were fixed before the run: adopt one only if it gains at least two correct intents on this set with no extra wrong route.

- **Result at the current defaults:** 21 of 25 correct, no wrong or needless `ROUTE`. The misses were two near-equal hub pairs (`simulation-and-hpc` against `advanced-simulations`, `nonlinear-dynamics` against `sciml-and-diffeq`, confidence 0.47 to 0.51), `brainstorming` scored 0.28 for need, and one plain question ("Fix the typo on line 3 of the README") that scored need 0.83 while Jev chose no skill (`inconsistent_need`).
- **No candidate met the rule.** `confidence` 0.60, `review` 0.70 and 0.85, and `need` 0.40 each changed nothing on the fresh set; `need` 0.25 gained one. On the 70 earlier intents `need` 0.25 gained two and `need` 0.25 with `review` 0.85 gained three, but those intents were read in earlier sweeps, so they cannot test a change. The defaults stay.
- **The agent router measured the same gates on agents** (`jev-agent-router/references/calibration.md`) and moved only `review`, to 0.85, for that skill; `need` 0.25 showed the same small gain there and was held back for the same reason.

Re-measured on 2026-12-24, after science-suite folded its two duplicate hubs into `deep-learning` and `statistical-physics` and the registered descriptions of science-suite and research-suite were rewritten. `calibration-raw.jsonl` and `calibration-raw-fresh.jsonl` held this run until the next paragraph's: 113 skills from the repository working tree, model `jev-1.14.0`, thresholds unchanged.

- **Result:** 31 of 35 correct on the tuning half, 30 of 35 on the held-out half and 23 of 25 on the fresh set, with no wrong or needless `ROUTE`. Shortlist recall is 68 of 68.
- **New set.** `calibration-set-science.json` holds 22 science intents on topics whose owning hub changed or that sit late in a long description. All 22 reach the shortlist, 18 route correctly and none route wrongly; the other four end in `REVIEW`.
- **One description was reordered because of it.** `statistical-physics` named tail fits, memory formation and physical learning after character 300, so stage 1 never saw them and four of the 22 intents missed the shortlist. The first 16 intents and the last six were each written before their first reply, but the wording was adjusted after seeing them, so this set is a regression check, not an independent test.
- **Three labels tightened.** The GROMACS, LAMMPS and SLURM intents no longer accept `simulation-and-hpc` (nor, for LAMMPS, `science-hub`), because its description now sends that work elsewhere. All three already chose the owner.
- The sets in `experiments/` are records of 2026-12-18 and still name the two merged hubs.

Measured once more the same day, after the dev-suite hub, `review-pr`, `test-generate` and `git-branch` descriptions were rewritten; the three `calibration-raw*.jsonl` files hold this run. Same catalogue size, model and thresholds: 32 of 35 on the tuning half, 29 of 35 on the held-out half, 24 of 25 on the fresh set and 18 of 22 on the science set, with no wrong or needless `ROUTE` and an acceptable skill on every shortlist. One or two intents per set moved between `ROUTE` and `REVIEW`, in both directions: no measurable change.

Checked against the released 4.1.3 on 2026-12-25 (replies not recorded): 61 of 70, 24 of 25 and 18 of 22, the same totals (62 of 70 with the label change below). "Debug a JAX function that returns NaN" is a near tie between `jax-computing` and `dev-workflows`, three of six runs each. Both descriptions cover it, so the label now accepts both.

Re-measured on 2026-12-30, after the three `herdr-tui-*` skills were removed. `calibration-raw.jsonl` holds this run (the other two raw files still hold the 2026-12-24 run): the same 70 intents, model `jev-1.14.0`, thresholds unchanged. The catalogue grew from 113 to 186 skills because more plugins are installed, so the totals do not compare directly with the earlier runs.

- **Seven labels changed, all before the first request, by one rule:** expect a skill that is installed, otherwise `REVIEW`. The three Herdr TUI intents (65, 66, 69) and two QML intents (9, 30) became `REVIEW`; 26 accepts `impeccable` under its new id; 33 accepts `chrome-devtools-mcp:debug-optimize-lcp`.
- **Result:** 32 of 35 correct on the tuning half and 30 of 35 on the held-out half, with no wrong `ROUTE`. Shortlist recall is 43 of 43.
- **One needless `ROUTE`:** "Verify this fix against the issue in Herdr TUI" (69) goes to `herdr-review`, whose description excludes the TUI. The other two TUI intents end in `REVIEW`. One intent is no reason to move a threshold.
- **A sweep again proposes only `need` 0.40** (one more correct on the tuning half, none on the held-out half), below the two-intent rule, so the defaults stay.

Limits: one catalogue, one model version, 60 intents (70 since the re-measurement) labelled by the skill's author, and routing accuracy only (not whether the task then went better). Recalibrate after a large change to the installed skills or the model:

```bash
python3 scripts/calibrate.py collect   # live: two requests per intent, skips intents already recorded
python3 scripts/calibrate.py sweep     # offline: tune on one half, report both
python3 scripts/calibrate.py compare --set references/calibration-set-fresh.json --candidate review=0.70 need=0.25   # offline: score a whole set under fixed thresholds
```

Delete `calibration-raw.jsonl` first to collect afresh. Edit `calibration-set.json` for another catalogue: an intent whose acceptable skills are not installed cannot be graded fairly.

## Which skills are eligible

Default (Claude Code):

- Plugins listed in `installed_plugins.json` whose key is `true` under `enabledPlugins` in the user or project settings. A plugin missing from `enabledPlugins` is left out. Skills come from the plugin's `skills/` folder and any `skills` paths in its manifest that stay inside the plugin. The plugin cache is not scanned directly, because it also holds old versions.
- Project skills (`.claude/skills`) and user skills (`$CLAUDE_CONFIG_DIR` or `~/.claude`, then `skills`).

Left out: skills with `disable-model-invocation: true`, skills with no description, a second copy of the same file reached through a symlink, a second skill with an id already taken, this skill, `using-superpowers`, `find-skills`, anything named in `--exclude` or `--loaded`, and, when `dev-suite:code-review` is in the catalog, four other code-review skills (`code-review-and-quality`, `mattpocock-skills:code-review`, `superpowers:requesting-code-review`, `ponytail:ponytail-review`). Those four split the route probability with it (see Calibration); they are still used when the user names one, and they return to the ranking if `dev-suite:code-review` is excluded or absent. Slash commands are not skills and are not ranked.

Skills built into the agent itself have no `SKILL.md` on disk, so they are never ranked: the router cannot suggest them, and a `NO_SKILL` reply does not cover them. The id is the frontmatter `name` under the plugin prefix; on the machine this was written on it equals the folder name for all 109 eligible skills, so which of the two the loader uses is untested.

The frontmatter reader handles plain, quoted, folded and block (`|`, `>`) scalars. It is not a YAML parser; a description written some other way reads as empty and the skill is left out, which `catalog` will show.

## What leaves the machine

To TypeSafe, per routed call: the intent; the id and first 300 characters of the description of every eligible skill; and, for the shortlist only, the full description and the first 700 characters of the body. An excerpt matching a credential pattern is dropped. Nothing else is sent, nothing is logged, and nothing is cached.

The credential patterns are a backstop, not a guarantee: they catch common key formats, `password: ...` style assignments, `password is <value with a digit>` and `Bearer <token>`. A bare 40-character string is not caught, because a commit hash would trip it. Writing a clean intent (SKILL.md section 2) is the real control. Redirects are refused so the API key cannot be forwarded to another host.

## Relation to multi-agent workflows

Skill routing answers "which procedure applies". It does not choose an agent, a model, a tool or a workflow, and it does not read quota state. A workflow such as `herdr-build` keeps its own gates: a route, a declined route or an unavailable router changes none of them.

## Published evidence, with its limits

- TypeSafe's skill-suggestion cookbook (452 requests, a 194-skill Hermes catalog, `jev-1.14.0`, agent `claude-haiku-4-5`): wrong skill loads fell from 15.7% to 7.9% and needless loads from 14.0% to 5.2%. It uses different questions and thresholds from this skill, and the published numbers are replayed from a cache.
- jev-agent-skill-router: 68 of 72 synthetic requests correct against 51 of 72 for a lexical baseline. Its README calls these exploratory, reused-data results, because the questions were revised after inspecting an earlier full run.

Neither result has been reproduced with this skill, on Claude Code, or on this catalog.

## Not verified

- Routing quality beyond the 60-intent calibration above, and any case where Jev's first choice is wrong.
- Whether `jev-latest` behaves like the model the thresholds were tuned on.
- Latency and cost on a real catalog.
- Codex, agy and OMP skill folders, and whether a bare name is what each of those agents loads by.
- Whether a plugin absent from `enabledPlugins` can still be active in some Claude Code versions (it would be missing from the catalog, never wrongly suggested).

## Deliberately left out

Each of these is in the design notes this skill started from, and none is needed for on-demand use. Add one when a measurement asks for it.

- A hook that routes every turn. A skill that must be selected cannot be the universal selector; that needs a `UserPromptSubmit` hook and a latency budget.
- A decision cache and a feedback store (which suggestions were loaded or declined).
- Recursive batch reduction for catalogs beyond a few hundred skills, and lexical or embedding pre-filters.
- A config file, per-agent adapters and JSON schemas. Flags and `--roots` cover it.
- Routing of agents, models or tools.
- The OpenRouter fallback in the draft script: none of the four sources documents one.
