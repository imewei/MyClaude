# Kinds of proposal

Contents: AI rules first; PhD proposal; thesis opening report (开题报告); grant; facility or computing time; humanities and social science; any kind.

The call, or the school's template, decides headings, order, limits and criteria. The outlines here are for when there is none. Limits and forms change every year, so read the current call and quote it in `brief.md` with its link and date. Do not state a limit from memory.

## AI rules first

Before drafting for a funder, school or facility, look up its current rule on generative AI, and write to `brief.md`: the rule in its own words, the link, the date read, and `Drafting: full` or `Drafting: assist`.

Read at the source on 2026-12-31; check again, they change:

- **NSFC (国家自然科学基金)**, [2026 application notice](https://www.nsfc.gov.cn/p1/3381/2824/99667.html): "不得使用由生成式人工智能直接生成的申请书，不得使用未经核实的生成内容". Use for following the literature must be checked by a person, declared and marked. **Assist.**
- **NIH**, [NOT-OD-25-132](https://grants.nih.gov/grants/guide/notice-files/NOT-OD-25-132.html): NIH "will not consider applications that are either substantially developed by AI, or contain sections substantially developed by AI, to be original ideas of applicants", and AI use found after an award can go to the Office of Research Integrity. **Assist.**
- Others differ, and a single call can add its own rule. No rule found: tell the user, use `full`, and advise asking the program officer or graduate school.

**Assist mode** writes no proposal text. The deliverable is `outline.md`, rendered to `writing_guide.md`:

- the call's requirements as a checklist, with dates and limits;
- for each section, the questions it must answer, its share of the length, and the evidence for each answer, cited by key;
- the decisions only the applicant can make, with what follows from each choice;
- aims as candidates, in note form, each for the applicant to accept, change or reject, with what the first science round found. Resolve an objection with `applicant: <the decision>` when it is theirs to make; `check` accepts that in this mode only and lists it.

Notes, not sentences to paste. Once the applicant has a draft, comment on it, with the second science round if the review has one. If the user asks for full text anyway, quote the rule and say what is at risk. Do not help hide AI use.

## PhD proposal or research plan

Reader: an admissions panel or supervisor asking whether the question is good and this person can do it. Usually about 3,000 words (roughly 5,000 Chinese characters). For a shorter one keep the methods and cut the review: one closest work per claim.

Title; abstract (about 200 words); introduction with the question and aims (20%); literature and gap (25%); methods with risks (30%); timeline (5 to 10%); significance (10%); references. One question, 2 to 4 aims, and a first year that produces something even if the main idea fails.

## Thesis opening report (开题报告)

Reader: a committee that decides whether the thesis may go ahead. The school's template fixes headings and length: ask for it. Without one, use the length the user gave; if there is none either, assume about 15,000 characters and say so.

选题背景与意义；国内外研究现状与述评（often close to half; a third in a report under 5,000 characters）；研究目标、内容与拟解决的关键问题；研究方案、技术路线与可行性分析；研究基础与工作条件；进度安排与预期成果；参考文献。The review ends in 述评: what the cited work leaves open and why. 研究基础 holds only what the student really has; mark gaps `[待确认：…]`. The header names the right degree (硕士 or 博士). A master's thesis carries one main study that one student can finish in the time left; put a second one in as an option at most.

## Grant

Reader: specialists scoring against published criteria, plus one who knows little of the field. Turn the criteria into a checklist in `brief.md` and note where the text answers each.

- **With a call:** use its headings in its order.
- **Without one:** summary with the central claim; aims; significance and gap; approach by aim (rationale, design, expected result, failure and alternative); preliminary evidence; timeline and milestones; team and resources; data management.
- **NSF** also asks for Intellectual Merit and Broader Impacts, as separate statements. **DOE** calls differ by office: tie each aim to the topic area the call names.
- **NSFC** (assist mode): 立项依据；研究内容、研究目标与关键科学问题；研究方案与可行性；特色与创新；年度计划与预期成果；研究基础与工作条件. Check against this year's 提纲.

Not included: budget figures, letters, biosketches and the funder's online forms. List them for the user. Take costs from the user.

## Facility or computing time

Reader: a panel that also asks "why here, and why this much?" Usually one to a few pages, so every sentence carries a number.

1. The question, and why it needs this source, beamline or machine rather than one easier to get.
2. The experiment: samples that exist now (number, state, characterization), conditions, the measurement sequence, controls.
3. **Feasibility in numbers:** expected signal and count rate or resolution against the effect; dose against the damage threshold; time range against the relaxation time. For computing: system size, steps, measured cost per step, scaling data on this machine, storage.
4. The request, derived line by line: shifts or node-hours = samples x conditions x time + setup + repeats.
5. What is done if beam or time is lost, the analysis plan, safety and hazardous samples, team experience.

A `checks` science review pays off most here: signal, dose and time are small calculations. Use `${CLAUDE_PLUGIN_ROOT}/skills/experiment-designer/references/in-situ-run-plan.md` for beamtime.

## Humanities and social science

Humanities: science review is normally `off`; add a chapter outline, name the corpus or archive and whether access is agreed, and argue the choice of framework. Methods are a way of reading: say what a passage would have to show to change the thesis. Many schools want MLA or Chicago; `render` writes author-year or numeric, so tell the user the final style needs a reference manager.

Quantitative social science: one design review by `research-suite:research-expert` (`advice`) before the outline. Cover sampling and its limits; whether each instrument measures the construct without assuming what the sources contradict or overlapping the predictor; the confounders the theory itself names; a sample size computed for the model that will be fitted, with effect sizes taken from comparable studies; ethics approval; the analysis fixed in advance (`research-suite:research-hub` for power and pre-registration), and what an unexpected or null result would mean.

## Any kind

- Fields the user has not given (institution, supervisor, grant number, date) are left out and listed in the delivery, or marked `[TO CONFIRM: …]`. Never invent a collaborator, facility access or an approval.
- Private or confidential material stays local: put only general terms into web searches and `find`.
