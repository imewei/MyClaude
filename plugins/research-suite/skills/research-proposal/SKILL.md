---
name: research-proposal
description: "User's own full proposal. Use when the user wants a full research proposal written, restructured or checked: \"write my PhD proposal\", \"draft a research plan on X\", \"turn my concept note into a grant proposal\", \"project narrative for this call\", \"beamtime or computing-time proposal\", 研究计划书, 开题报告, 基金申请书. Any field, English or Chinese; physics topics can be reviewed by the science-suite agents. If the idea is still notes, or only aims or a novelty check are wanted, use research-spark; for a topic survey use lit-review."
argument-hint: "[topic or workspace] [--kind phd|thesis-opening|grant|facility] [--science off|advice|checks|pilot] [--lang en|zh]"
---

# research-proposal

Writes a proposal for research not yet done. Two things sink a proposal that reads well: a reference that does not exist, and a plan that breaks the physics. So references enter through a script that checks DOI records, never from memory, and a physics topic is argued out with the science-suite agents before the methods are final.

**Arguments:** $ARGUMENTS

`<skill>` below is `${CLAUDE_PLUGIN_ROOT}/skills/research-proposal`. All commands are `python3 <skill>/scripts/proposal.py <command>`; run it with `--help` for the options. In the reference files, put the same plugin folder in place of the `CLAUDE_PLUGIN_ROOT` variable.

## Workspace

Work in `proposal_<slug>/` in the user's directory. If it exists, read `brief.md` and continue from the first unfinished step.

| File | Holds |
|---|---|
| `brief.md` | What was decided: kind, call, reader, language, length, drafting mode, science review, outline |
| `refs.json` | References. Written only by `add`, `add-manual` and `remove` |
| `claims.md` | Every number the argument rests on, and where it comes from |
| `science/` | Briefs to the agents, their replies, `issues.md`, small calculations |
| `draft.md` | The text, citing `[@key]` and marking numbers `{C3}`. In assist mode `outline.md` takes its place |

## 1. Scope

Read what the user gave first: notes, call text, a concept note, earlier drafts. If a research-spark workspace exists (`_state.yaml`), reuse it and do not redo its work: question and aims from `07_architecture.md`, evidence plan from `08_evidence.md`, sources from `04_landscape.md`, open risks from `09_review.md`. First run `python3 ${CLAUDE_PLUGIN_ROOT}/skills/research-spark/scripts/workspace_check.py <workspace>`. If it does not exit 0, the project is unfinished or part of it is outdated: tell the user which stages, and treat what comes from them as open, not settled. Its sources still go through `add`.

Then read [references/proposal-kinds.md](references/proposal-kinds.md) and settle, asking in one round only for what is missing and changes the result:

- **Kind, call and reader.** For a grant or facility proposal ask for the call text or its link; its headings, limits and criteria override everything here. Compare the deadline, page limit and eligibility the user states with the ones published, and check that this institute or programme takes this type of application; finding a wrong date is worth more than a good paragraph.
- **Drafting mode.** `full` writes the text. `assist` does not: some funders refuse text written by AI (NSFC) or do not accept it as the applicant's own ideas (NIH). The kinds file says how to check and what assist mode delivers. Decide this before writing anything and record it in `brief.md` as `Drafting: full` or `Drafting: assist`; `check` does not run without it.
- **Language and length** (the body as `render` counts it: everything but the reference list, unless the call says otherwise), and what the applicant has: data, samples, instruments, code, computing time.
- **Science review**, next section.

If the question itself is still open (several ideas, no hypothesis), say so and offer `research-suite:research-spark` first. Without a user to ask, take the requirements from the request, write the rest into `brief.md` as assumptions, and list them in the delivery.

**An existing proposal to check or restructure** goes through the same steps, with its text as the draft. Leave the user's file alone: copy the text to the file `check` reads (`draft.md`, or `outline.md` in assist mode), add each listed reference with `add` or `add-manual` (a refusal is a finding), replace its citations by keys, delete the typed list, and tag its numbers. Run the first science round on the whole text, then `check`; if the text is rewritten, the second round (step 6) reviews the answers to the objections. For "check", stop there and report the findings by place and severity; rewrite only if the user asked for it. For a funder that does not accept AI-written text, report only.

## 2. Choose the science review

| Level | The agents | Default for |
|---|---|---|
| `off` | are not called | topics where no quantity decides whether the plan works, such as most humanities |
| `advice` | review in writing, run nothing | surveys, experiments with people and other quantitative designs outside physics (`research-suite:research-expert` alone) |
| `checks` | also run small calculations: estimates, a power or dose budget, a toy model, minutes on this machine | physics, materials, dynamics, simulation; also the physics of imaging and sensing, where the plan stands or falls on signal or dose |
| `pilot` | also build and run a pilot model | only when the user asks |

Write one line to `brief.md`: `Science review: checks`, or `Science review: off (reason)`. Tell the user which level is running and that they can change it. If a physics topic needs the science suite and it is not installed, write `off (science-suite not installed)` and say in the delivery that nobody reviewed the physics. Never present your own opinion as that review.

For any level but `off`, read [references/science-review.md](references/science-review.md) now. It holds who to ask, the brief, the reply format and how objections are settled. The review happens twice: on the question and aims **before** the outline (step 4), and on the written methods (step 6). A quantitative study outside physics gets the first round only, from `research-suite:research-expert`.

## 3. Collect references

Search with the web tools, the user's library (Zotero, if connected) and `proposal.py find "<words>"`. For a broad survey load `research-suite:lit-review`; for soft matter, search by the term families in `${CLAUDE_PLUGIN_ROOT}/skills/landscape-scanner/references/soft-matter-vocabulary.md`.

For each work worth citing:

1. Open it, at least the abstract. `--read abstract` means you read the abstract itself, not a search snippet; a value from a figure, table or method needs `full`.
2. `add <workspace> <key> <doi or arXiv:id> --title "<title>" --read full|abstract`. It stores the publisher's record and refuses a DOI that does not exist, that belongs to another work, or that is retracted. A refusal means the citation was wrong: search again; do not adjust the title until it passes. If it shows a correction notice, read the notice and check that it leaves the value you use alone; if you cannot open it, tell the user.
3. No usable DOI record: `add-manual ... --type <type> --checked "<page opened or library entry>"`. This covers books and theses, and every article published in Chinese, because its DOI record often holds an English title and pinyin names: pass the DOI with `--doi` and it says where your entry differs from the record. These stay on a list the user confirms.

To correct an entry, `remove` it and add it again; do not edit `refs.json`.

**Look for the same study before you claim a gap.** Search the exact question, in general terms if the idea is confidential, with the synonyms other groups would use, and again with the method or population changed. Name the closest one to three works in the brief and say what this proposal does that they did not. If one already did it, tell the user and change the design, not the wording. For clinical topics search PubMed first. `find` knows few Chinese articles: use the journals' own sites, PubMed and NCPSSD, and say which databases (often CNKI and Wanfang) you could not search.

Papers named by an agent, or remembered, are search leads and take the same path. There is no target number of references: cite what the argument needs, and include the work that argues against it. If the web is unavailable, stop here and say so; a proposal without checkable references is an outline.

## 4. Shape it, then get the outline approved

Draft the question, the gap and 2 to 4 aims. Each aim says what would show it **wrong**. Run the first science round on them, and change the aims where an objection holds. The plan must stay one this applicant can finish: when a fix adds a study, an instrument or a sample, drop something else or make the addition optional.

Show the user the outline: title, the question, the aims with their failure conditions, sections with lengths, what the science round changed, open objections, and the key references. **Wait for approval before drafting**: rewriting an outline takes a minute, rewriting a proposal takes a day. If the user leaves it to you, state the choices and go on. Without a user, record the outline in `brief.md` and go on.

## 5. Draft

In `assist` mode write `outline.md` instead, as the kinds file describes, then go to step 8; steps 6 and 7 need a text that the applicant has yet to write. If the review has two rounds (step 2), say in the delivery that the second is still to come, and run step 6 on the applicant's draft when they bring it.

Read [references/drafting.md](references/drafting.md). Write in the order the argument depends on, one section at a time: aims, methods with risks, timeline, background and gap, significance, then introduction and abstract last.

- Cite by key: `[@koga2012; @li2020, p. 4]`, or `@koga2012 showed` in the sentence. Never type a citation or a reference list.
- Give every number the argument rests on a row in `claims.md`, and tag it in the text: `an activation energy near 80 kJ/mol {C1}`. When a number changes, its tag finds every sentence that used it.

```markdown
| id | claim | value | status | source |
|---|---|---|---|---|
| C1 | bond-exchange activation energy | 80 kJ/mol | cited | @montarnal2011, Fig. 3 |
| C2 | dose per XPCS series | 12 kGy | computed | science/dose.py |
| C3 | samples per batch | 6 | user | user's message |
```

Status is `cited`, `computed` (source is a file in the workspace that produced it), `estimated` (source is the formula and inputs), `assumed`, or `user`. Text must match the status: an estimate is written as one, and **a preliminary result exists only if the user has it or a calculation here produced it**.

After each section run `check <workspace>` and fix what it finds before the next one.

## 6. Second science round

Send the methods, timeline and `claims.md` to the same agents and ask them to break the plan. Leave `draft.md` alone until every reply is in, or they review a text that no longer exists. Settle objections as the science-review file says. A blocker left open fails the check, on purpose: change the plan, answer it with evidence, or bring it to the user.

**Then cut, whether or not this round ran.** Review adds conditions and numbers, so the text is now longer and denser than its reader wants. Bring it back to length before the prose passes: move what only a specialist needs into `claims.md`, keep the numbers that decide something, and read it as the committee member from another field. They should find a plain definition of the central term, the governing relation or a sketch of the idea, and why each aim matters.

## 7. Finish the prose

Follow "Prose passes" in the drafting file. It assigns the installed writing skills one job each. After every pass run `compare <before> <after>`; it fails if a number, citation or tag was lost or added. Finish the changes of content first and take the `<before>` copy after them. A cut or addition you planned also shows up: check that the list is exactly that change.

## 8. Check, render, deliver

```bash
python3 <skill>/scripts/proposal.py render proposal_<slug> --online -o proposal_<slug>/proposal.md --style author-year --lang en
```

It checks every record against its DOI again, refuses to write while a check fails, then resolves citations, removes the tags and adds the reference list. For Chinese pass `--style numeric --lang zh` (GB/T 7714) unless the school or call asks for another style. In assist mode it reads `outline.md`; write to `writing_guide.md`. Exit 2 means the check did not run, which is not a pass. For Word or PDF, convert `proposal.md` with `pandoc` if it is installed, or use a Word skill such as `document-skills:docx`, and look at the pages.

Read the rendered file once from start to end as the reviewer the brief names. Check each number in your message against it, and each quotation, there and in the file, against its source: mark what you left out. Then tell the user, in this order: where the file is; what they must confirm (`WARN` lines, assumptions, `[TO CONFIRM]` fields, manual references); what the science review changed and what it left open, or that it did not run; and the funder's rule on declaring AI use. In assist mode that rule comes first, because it is why there is no text to paste. The checks show that references exist and tagged numbers have a source; `check` lists values without a tag, and each one needs a tag or a reason to go without. They do not show that a paper says what the text claims, so ask the user to read the key ones.

## Afterwards

The plan can go straight to work: `/science-suite:run-experiment` for a protocol, `science-suite:advanced-simulations` to plan a simulation aim (`science-suite:md-sim` runs one from a structure file), `science-suite:statistical-analysis` for a sample size, `research-suite:research-hub` for a beamtime log. New results come back as `computed` rows in `claims.md`, and the tags show which sentences to revise.
