# Changelog

## v4.3.2 (2027-01-01)
Routing fixes for the two skills added in 4.3.0.

### research-suite
- `research-hub` and `research-practice` send a sample size, power or test calculation to `statistical-analysis` when science-suite is installed. Study design stays with `research-methodology`.
- `research-practice` sends the user's own proposal to `research-proposal`.
- `research-proposal` stops its check until `brief.md` says `Drafting: full` or `Drafting: assist`. Two different values also stop it. Before, a missing line counted as `full`, also for a funder that refuses AI-written text.
- `research-proposal` runs the workspace check of a `research-spark` project before it reuses its results, and sends simulation aims to `advanced-simulations`.
- `research-methodology` and `research-expert` choose a test from the design, not from a normality test. The description of `research-expert` sends a sample size or a test on its own to `statistical-analysis`.
- `prototype_skeleton.py` and `.jl` compute the displacement from the first stored step; before, they averaged the squared position and called it mean-square displacement. The Python one checks x64 instead of changing the global setting on import.

### science-suite
- The agents `jax-pro`, `julia-pro`, `ml-expert` and `statistical-physicist` know the `statistical-analysis` skill, `science-hub` leads to it directly, and `/run-experiment` uses it for the number of trials and the analysis.
- `stats_jax.py` has `paired_power` for the sample size of a paired design; `power` covers separate groups only.
- `ml-and-data-science` no longer claims group comparisons in its description; it names `statistical-analysis`.
- The permutation test of `stats_jax.py` no longer reports p = 0 when values near the largest float64 number overflow,
  and a comparison whose mean overflows is an error.
- Code examples follow the agent standards: solver status is checked with `SciMLBase.successful_retcode`, Julia functions accept any real number type, and a terminated solve is checked for its event.
- The NumPyro example in `bayesian-ude-jax` rejects a failed solve; before, one failed chain ended the whole vectorized run.
- `jax-computing` says how a reusable library handles x64, and `jax-optimization-pro` warns that invalid padding values make gradients NaN.
- The prompt hook and `science-hub` send scikit-learn, XGBoost and cross-validation to `machine-learning`, not to `ml-and-data-science`.

### Agent standards
- Eight rules that conflicted with working JAX and Julia code are reworded; see `agent-standards/CHANGELOG.md`.

### Tools
- `routing_checker.py` requires `statistical-analysis` and `research-proposal` and the skills closest to them to name each other.
- The documentation lists every route between the science-suite hubs and the hand-offs between suites as the skills define them.
- A new test fails when a Julia example in a skill breaks one of three checkable rules of `agent-standards`.

## v4.3.1 (2027-01-01)
Documentation cleanup. No skill, agent or command behaves differently.

### All suites
- Code blocks in the skills and their references name their language. 395 had none; most are diagrams, equations and file trees and are now `text`.
- The `research-suite` plugin description is shorter (490 characters, limit 500).

### Tools
- `doc_checker.py` reads a code block nested in a longer fence and no longer reports it as empty. It accepts more language names, among them `graphql`, `ts` and `dockerfile`.
- `doc_checker.py` no longer reports long lines, and expects code examples in command files only. `make verify` now prints no findings.

## v4.3.0 (2027-01-01)
Two new skills: `/research-proposal` writes full research proposals, and `/statistical-analysis` analyzes research data.

### research-suite
- `/research-proposal` writes or checks a PhD proposal, 开题报告, grant narrative or facility proposal, in English or Chinese. `proposal.py` fetches each reference from its DOI record, refuses invented, mismatched and retracted works, and writes the reference list. Sources without a usable record (books, many Chinese articles) are entered by hand and listed for the user to confirm. Tagged numbers in the text trace to a source in `claims.md`, and values without a tag are listed.
- For physics topics the science-suite agents review the aims and then the methods, in two rounds, and an open blocker stops the final file. `--science off|advice|checks|pilot` sets the depth. A survey or other quantitative study outside physics gets one design review from `research-expert`.
- For funders that do not accept AI-written applications (NSFC, NIH) it prepares the outline, checked references and review, and leaves the text to the applicant.
- `research-spark` asks sharper questions while it generates ideas: which limit stopped a failed approach and whether it is gone, whether a trade-off comes from the physics or the measurement, what a borrowed idea predicts and where it breaks, and what a simpler method would miss.
- The Stage 5 check of `research-spark` reports a shortlisted idea that is missing from the ranking, or that was not rejected but has no scores. It prints the rating names declared in the file; before, it always printed the default ones.
- The guide for memory and learning claims no longer uses a baseline that assumes no aging for an aging material, and its worked learning claim is tested against the untrained control of the same age.
- `research-spark` names no favorite idea before the literature check. The user picks the 3 to 5 ideas to check, or they are chosen for variety.
- `research-proposal`, `scientific-review`, `research-spark` and `lit-review` start their descriptions with what sets them apart. With many plugins installed, Claude Code shortens descriptions, and a request to check your own proposal went to `scientific-review`. The agents `research-expert` and `research-spark-orchestrator` now point to `research-proposal`.
- `research-practice` sends the write-up of an active `research-spark` project to the concept note after Stage 9; before, it named Stage 1.

### science-suite
- `science-hub` points to `/research-proposal` for a proposal around a scientific problem.
- `/statistical-analysis` guides the analysis of research data: it names the independent unit first, chooses by design, and writes up effect and interval. A JAX script in float64, checked against SciPy, covers Welch contrasts, paired designs, trends, exact permutation tests, bootstrap intervals, equivalence and sample size; Julia recipes cover the comparisons, mixed models, equivalence and sample size. It stops when the same unit label occurs in two groups, until the user says whether the design is paired.
- `statistical-analysis` replaces the sub-skill `statistical-analysis-fundamentals`. `/analyze-data` uses it and now runs only when typed, so that the two do not compete for the same request.

## v4.2.2 (2026-12-31)
Fixes from a cross-analysis by Claude, Codex and Antigravity. Each one was checked against the code first.

### dev-suite
- The `SessionEnd` hook no longer writes its progress file through a symlink. A cloned repository could plant one, and closing the session then overwrote any file the user could write.
- `/git-branch finish` merges only if the checkout and pull succeeded, reviews commits that a rebase brought in before a direct merge, and recognizes a branch whose PR is already merged. It deletes a remote branch only while that branch is still at the merged commit.
- `/fix-commit-errors` edits only the workflow named by `--workflow`; before, some fixes changed and pushed every workflow file. The failed log goes to a temporary file, not into the repository.
- `herdr-plan`, `herdr-build` and `herdr-review` accept a reviewer's folder-trust question themselves, for a terminal they started in the current repository or its worktrees. Permission and login questions still go to the user.
- `herdr-review` starts Codex when a Codex plugin provides an MCP server, and describes a cross-analysis without a diff.
- `quality-specialist` no longer recommends an epsilon floor for a NaN gradient.

### research-suite
- `convergence_study.py` no longer reports a diverging series as converged, and computes the order correctly for unequal refinement ratios.
- The review check no longer repeats its warning after a write to an unrelated file.

### science-suite
- `h5_to_zarr.py` no longer deletes an existing group that it did not start, and opens the source before replacing a group. Groups left unfinished by 4.2.1 or older need `--force`.
- The NaN/Inf hook ignores commands that only search or print source text, such as `git diff` or `grep` in a source folder. It still checks program output, data and log files, and matches a folder search finds in them.
- The PINN example uses independent keys for its three samplers.
- `science-hub` routes time series to `time-series-analysis`.

### Validators
- The marketplace validator compares the skill lists of `marketplace.json` and `plugin.json`.
- The doc checker now reads skill files. It had skipped all of them.

## v4.2.1 (2026-12-30)
The version is bumped because 4.2.0 was already installed from `main`: `claude plugin update` compares versions and would have skipped these fixes.

### All suites: integrity
- `app-developer`, `automation-engineer` and `python-pro` no longer declare `isolation: worktree`. Their copy branched from the default branch, so on a feature branch they saw neither its commits nor uncommitted work, and no workflow brought their edits back.
- About 90 bundled reference files, scripts and templates in seven skills (`numpyro-core-mastery`, `jax-physics-applications`, `jax-core-programming`, `neural-network-mathematics`, `training-diagnostics`, `jax-optimization-pro`, `research-quality-assessment`) are now linked from their `SKILL.md`; before, nothing led Claude to them. `make validate` fails when a reference file cannot be reached.
- Documentation checked against the code: skill counts, agent hand-offs, manifest and command fields, and validator flags corrected.
- Removed 38 stale `Version: 1.0.x` footers. Two skill descriptions are corrected (Julia reinforcement learning and neural architectures); the rest are unchanged. After the routing-tree and hand-off edits, all 89 trigger evals passed in one run each.

### dev-suite
- `/git-branch` runs in the current session. `clean` and `rollback` preview and then ask; before, a dry run was the default and the only way past it was `--yes`, which skips the question. `clean --base` can delete a branch merged into that base, and `finish` removes a worktree before its branch.
- `/fix-commit-errors` turns a PR number or commit SHA into a run ID, which is all its engine accepts, and stops when no commit is found instead of listing failures from every branch. PR reviews read files at the head commit, not by branch name.
- The `SessionEnd` progress file no longer makes a clean repository look dirty.
- `jev-skill-router`: the calibration set no longer expects the removed `herdr-tui-*` skills, and was measured again: 62 of 70 requests as labelled, none sent to a wrong skill, one sent to a skill it did not need.
- The REST and SQL examples mark HTTP and SQL text as such instead of as Python.
- Three examples fixed: the GraphQL cost limit let `first: $n` and `last` requests of any size through, the exactly-once consumer updated a `revenue` table that had no row, and a failure in the shadow system could fail the live request.

### research-suite
- The review check reads Word headings; a complete `.docx` review was reported as missing its summary and recommendation. It also ignores projects that sit inside a folder named `reviews`.
- With several research-spark projects in one workspace, completed tasks are no longer logged to the first one.
- `/paper-implement` and `/replicate` say what to do when a named suite is not installed, and `research-spark` says how to resolve `${CLAUDE_PLUGIN_ROOT}` in sub-skill commands.
- The mass-conservation test example indexed the stacked trajectory wrongly, and the Julia bridge returned an array where the convergence study needs one number.

### science-suite
- The NaN/Inf check no longer fires on prose such as "NaN/Inf check", and no longer skips result lines that contain "find" or "FD". It still catches a metric in running text, such as "loss nan, lr 1e-3" or "Loss is nan, stopping training".
- Prompt hints ignore `.md` file names and "pay attention to".
- Fixed reused random keys in three examples; `numpyro_example.py` now recovers its true parameters (sigma 0.49 for 0.5; before 0.00, with 362 divergences).
- `vqe_hydrogen.py` compares with the ground state of its own Hamiltonian; it used a value for real H2, so a converged run reported a 0.4 Ha error. `md_lennard_jones.py` finds the first g(r) peak (1.09; before, its search window ended at 0.985).
- Hand-offs corrected: CUDA to `simulation-expert`, PINNs to `pinn-engineer`, symbolic math to `python-pro`, normalizing flows to `neural-network-master`, Julia profiling to `julia-implementer`, XPCS data in `/analyze-data` to `correlation-experimental-data`.
- `/run-experiment` explains `--seed` and `--trials`. The NumPyro example index lists only files that exist, and an unfilled template was removed.
- `jax_md_advanced.md` is rewritten: half of its examples failed, some calling functions or arguments that do not exist. The Stillinger-Weber potential had the wrong cutoff, and the DPD forces did not conserve momentum. Every block now runs, and silicon gives the expected -4.3366 eV per atom. The JAX-MD parts of three other files are corrected too.
- `pinn_heat_equation.py` compiles its training step: 1 to 3 minutes on a CPU, before about an hour.
- NumPyro examples: `hsgp.py` converges (R-hat 1.01, 4 chains, no divergences; before 2.3). It had lost a square root, its Bessel terms gave wrong gradients at short length scales, and the sampler now uses a non-centred day-of-year effect and a dense mass matrix. `gaussian_shells.py` needs `jaxns<3`, not an old JAX, `prodlda.py` runs with current NumPyro, and `cvae.py`, which held only a description, is removed.
- Replaced calls that do not exist or were removed: `jax.partial`, `sympy.stats.cumulant`, `az.waic`, `az.plot_kde`, and `feature_names` in the PySINDy constructor.
- Examples that ran but gave wrong results: the bidirectional LSTM dropped most of what its backward pass had read, the JAX-MD quick reference had the force sign reversed, and the Wiener-Khinchin example was off by the sampling rate. Continuous-action PPO and DDPG now clamp actions, the Stillinger-Weber energy works under `jit`, and H-AdResS uses the nearest periodic image.
- `point-processes` names Julia packages that exist: `PointProcesses.jl` can be installed but has no Hawkes process, and `MultivariateHawkesProcesses.jl` was never registered (`NetworkHawkesProcesses.jl` is). It no longer promises EM kernel estimation. The JAX-CFD convergence check says to reduce the time step with the grid.
- `jax-md` 0.2.29 needs `jax<0.11`. The JAX-MD references say so and give an install line for JAX 0.12.1, on which every block was run.
- The `py-pde` Fokker-Planck example gave NaN; its box and time step now fit the drift, and probability is conserved.
- Python and Julia code blocks in the skills were run against current packages, and the errors found are fixed. Excerpts, and blocks that need a service, credentials or your data, were not run in full:
  - Rewritten: `jax_cfd_advanced.md` and the JAX-CFD section of `api_reference.md`, `orbax_checkpointing.md` (exact resume tested), the Hawkes process fit (`tick` no longer works on current Python; the Bayesian version also sampled one name twice and could not run), and the Julia reinforcement-learning agents (DQN and PPO in Lux; `ReinforcementLearning.jl` 0.11 dropped the old ones).
  - Julia calls corrected: piecewise-deterministic processes, Lux recurrent layers, learning-rate schedules, MLJ learning networks, Genie JSON requests, polynomial chaos, and equilibrium networks.
  - Python calls corrected in the Optax, Flax NNX, JAX transformation, Diffrax, NumPyro, ArviZ, LangChain, SageMaker, Albumentations and fairchem examples. The JAX-Julia examples no longer unroll long loops inside `jit`.
- Every Python and Julia example block was then read line by line. Examples that ran but gave wrong results are corrected, and most were checked against exact values or a second library:
  - Bayesian: swapped negative-binomial and zero-inflated Poisson arguments, `LocScaleReparam` that did not decenter, posterior predictive samples that were the observed data, a custom distribution without its normalisation, and a mixed HMC/Gibbs sampler that ignored the discrete state (also in `blackjax-custom-sampler.py`).
  - Neural networks: backpropagation gradients scaled by the output size over the batch size, the convolution kernel gradient, FFT convolution that wrapped around, power iteration that did one step, and a dead-neuron count (also in `analyze_activations.py`) that flagged healthy ReLU layers.
  - JAX: parameter freezing that did not freeze, layer checkpointing that saved no memory, event times, the Stratonovich correction, implicit differentiation of a fixed point, and NaN gradients in the Lennard-Jones examples. The QAOA and quantum-classifier examples are rewritten in plain JAX; QAOA minimised the cut.
  - Statistical physics and data: the structure-factor normalisation and grid, the correlation bootstrap, the DLS fit start value, the chimera detector, and per-chunk data cleaning.
  - Julia: `@distributed` loops that returned before the work was done, shadow prices, SymbolicRegression output, Zarr/YAXArrays calls, and layers without parameters in gradient code.

### agent-standards
- The Claude settings adapter allows `git push`, `git rebase`, `git reset` and `gh release` without a prompt; force-pushes and remote branch deletion still ask or are denied. The project profiles are 1.0 to 1.9 kB shorter, with every rule kept.

## v4.2.0 (2026-12-29)
### dev-suite: herdr-tui-* skills removed
- Breaking: removed `herdr-tui-plan`, `herdr-tui-build` and `herdr-tui-review` (dev-suite: 21 → 18 registered skills). No herdr skill runs under the Herdr TUI (`HERDR_ENV=1`) any more; `herdr-plan`, `herdr-build` and `herdr-review` work in the Herdr GUI and still refuse to start under the TUI.
- The jev-skill-router calibration set still has three intents that expect the removed skills. They need a new live run.

### Development
- `uv.lock` refreshed: anyio 4.17.0, coverage 7.18.1, imagesize 2.0.2, numpy 2.6.0 and types-pyyaml 6.0.12.20261229.
- Each suite has an icon (`.claude-plugin/icon.png`).
- `make validate` runs `claude plugin validate --strict` on every plugin, not only on the marketplace, so a malformed agent file now fails it.
- The documentation checker reports only real TODO markers (`TODO:` and `TODO(name)`).

### agent-standards
- New coding-behavior rules, tighter precision rules and installer fixes; see `agent-standards/CHANGELOG.md`.

## v4.1.8 (2026-12-25)
### research-suite: `daily-research-journal`
- Fix: Nature links (`nature.com/articles/<code>`) now give the article's DOI, so the same paper is recognised when another feed carries it with a DOI.

## v4.1.7 (2026-12-25)
### research-suite: `daily-research-journal`
- Fix: the new ACS and RSC links (`/article/doi/<DOI>/<number>/<title>`) gave a DOI with the number and title still attached, which would have put broken links in the vault's source ledger. DOIs already saved in the state are corrected on the next run.

## v4.1.6 (2026-12-25)
### research-suite: `daily-research-journal`
- Built on the [imewei fork of netnewswire-mcp](https://github.com/imewei/netnewswire-mcp). `fetch`, `screen` and `read` over 26 live feeds took 31 s instead of 292 s, with the same 28 new papers. Upstream still works: the helper asks the server which arguments it takes.
- Each article is read from its own feed, searches cover only the approved feeds, and `feed_limit` is 1000 (upstream: 200), so large feeds are no longer cut. If a feed used to be `SATURATED`, the next run can bring in older articles it had missed.
- New opt-in step `drj.py mark-read` (setting `mark_read`, off by default) marks the articles screened since it was turned on as read in NetNewsWire and leaves the reading queue unread; `--undo` reverses it.
- New installs keep their state in `~/.local/state/daily-research-journal-claude/`. The old folder is also used by the Hermes version of this skill, with an incompatible `state.json`; existing state stays where it is.
- First run against a live NetNewsWire; the contract reference now says what was confirmed.

## v4.1.5 (2026-12-25)
### science-suite: triggering
- `deep-learning` and `julia-language` now load for short questions that look easy to answer directly, such as "CNN or vision transformer?" or "how do I make this type-stable?". Before, such questions were often answered without the skill.

### Repository: tests
- `make test` and `make verify` run the `daily-research-journal` check against the real `claude-obsidian` engine, which was skipped before. They download one pinned commit on first use and skip the check, with a message, when the download fails.

## v4.1.4 (2026-12-25)
### All suites: consistency
- Prompt hints ignore background task notifications (dev-suite and science-suite).
- When `research-spark-orchestrator` stops with a missing stage artifact or an invalid `stages_completed`, the `SubagentStop` hook now sends it back once to fix that. Before, only the user saw the message.
- science-suite: removed the `SubagentStop` hook, which never matched an installed agent, and the `SessionEnd` progress file, a copy of the commit list and changed files that Claude Code already shows at session start (dev-suite still saves its own). The NaN/Inf check no longer fires on names such as `nan-debug`.
- Every agent lists only tools a subagent gets, and all three suites word the hand-off to other agents the same way. `jax-pro` and `julia-pro` name `quality-specialist` for an independent audit.
- Every router has one routing tree; the distinctive terms of the removed tables moved into the trees.
- `dev-hub`, `science-hub` and `research-hub` say where work goes when it leaves their suite, and what to do when the other suite is not installed.
- The marketplace and each `plugin.json` describe a suite in the same words. Cross-suite tests now include research-suite and check these rules.
- Documentation checked against the code: model names, skill and hook counts, command descriptions, hub contents and MCP use corrected.

## v4.1.3 (2026-12-25)
### dev-suite review and routing
- `/git-branch`: `rollback` refuses to reset over uncommitted, untracked or ignored files and can revert a range with merges; `clean` judges a remote branch by its own tip; `finish --all` visits each branch, a failed PR lookup no longer counts as "no PR", `--no-delete` keeps the remote branch, and commits already on the branch are reviewed before a direct merge.
- `herdr-flow.sh status` writes nothing, so looking at a run no longer takes it over or restarts its wait clock; `next` and `status` still report a failed test run.
- `/fix-commit-errors` checks with a dry-run push that its fixes will reach the dispatched branch of `--repo` before it changes anything.
- `/run-all-tests` edits only when fixing was asked for; `/modernize` never picks a big-bang migration by itself; `/docs` preview flags stop before writing; `/code-review` includes untracked files; `/review-pr --focus` runs one agent.
- The Stop hook blocks only the session that leads the Herdr run, not every session in the repository.
- Removed the `SubagentStop` and `StopFailure` hooks: the first only labelled every subagent, and Claude Code ignores the output of the second. Prompt hints no longer fire on words inside other words ("rest of the data", "aging", "beam energy").
- Review agents have no write access. Agents list only tools a subagent can use, and hand work back to the caller instead of a delegation they cannot make.
- Hubs have one routing tree each (the duplicate tables are gone) and say to open the selected target first. `architecture-and-infra`, `backend-patterns`, `data-and-security` and `dev-hub` descriptions say when to use them; `dev-hub` is the fallback.
- Corrected examples in the sub-skills that failed or gave wrong results when run.
- Seven trigger evals check that a hub leads to the right sub-skill.
- Sixteen sub-skills now cover what their descriptions promise, mostly as reference files opened when needed: HATEOAS; Memcached, CDN, write-through and write-behind; the OWASP Top 10 (2025); Prisma, TypeORM and Flyway; memory profiling for JAX and Julia; GitOps and environment promotion; Tempo and TraceQL; README, runbook, ADR and OpenAPI templates; Cypress; merge conflicts and stacked pull requests; GitLab runners and the Kubernetes agent; RabbitMQ, exactly-once and event sourcing; service discovery, bulkheads and trace propagation; OpenSearch and Typesense; Azure Key Vault and TLS certificates; DAST with ZAP.
- The circuit breaker example admits one probe while half-open and ignores wall-clock changes, `get_with_mutex` stops waiting after a limit, and the API error examples share one shape. Examples no longer use end-of-life Node.js versions or `latest` scanner images.

## v4.1.2 (2026-12-24)
### Routing reorganisation
- Removed `/science-suite:deep-learning-hub` and `/science-suite:statistical-physics-hub`; use `deep-learning` and `statistical-physics`, which now cover both (science-suite: 23 → 21 registered, 144 → 145 sub-skills).
- Each shared sub-skill has one owning hub; other hubs point to it.
- Skill and agent descriptions say when to use them instead of how they route, and the listed descriptions are shorter. Prompt hints send molecular-dynamics, cluster and measured-scattering requests to their new owners.
- Trigger evals grade the first skill picked as well as the skill reached.
- Every routing hub, plus `correlation-analysis` and `research-practice`, tells the model to read the selected sub-skill before answering. A test enforces it.
- Computing XPCS g2 or two-time maps from detector frames goes to `correlation-computational-methods`; fitting computed maps goes to `correlation-experimental-data`.
- Routing trees corrected where one request matched two sub-skills or named the wrong one: parameter identifiability for any model, interacting hysterons, Kovacs memory, XPCS under shear, custom VJPs, PackageCompiler, classical-model training and beamtime logs.
- `jev-skill-router` re-measured on the current 113-skill catalogue: no wrong route, and an acceptable skill on every shortlist. New `calibration-set-science.json` covers the reorganised hubs. `jev-agent-router` re-checked on 30 agents with unchanged results.
- `statistical-physics` names tail fits, memory formation and physical learning within the first 300 characters of its description, which is all the router ranks on.
- `make eval-triggers` lets the runner read the suite's own skill files. Earlier runs denied every sub-skill read, so results from before this change are not comparable.
### science-suite: JAX and Julia skill refresh
- Five new sub-skills, one removed (140 → 144): new are `consensus-monte-carlo`, `julia-neural-operators`, `julia-nonlinear-linear-solvers`, `julia-scientific-data` and `pyside6-scientific-gui`.
- Removed `nlsq-core-mastery`, because NLSQ is deprecated. Use Optimistix and Optax.
- Broken snippets fixed, and Julia code rewritten for SciMLBase 3, ModelingToolkit 11, NeuralPDE 7 and NetworkDynamics 1.x.
- Examples use float64 with JAX x64 enabled, and Julia GPU code no longer drops to `Float32`.
- New input-validation and Julia environment references, and six Julia routing cases. The trigger evals were not run.
- Incidental library version numbers removed from skill text. dev-suite and research-suite follow the same precision and solver rules.

## v4.1.1 (2026-12-22)
### science-suite, research-suite: soft-matter and synchrotron focus
- Five new sub-skills (135 → 140): `polymer-network-synthesis`, `saxs-waxs-reduction`, `xas-xes-spectroscopy`, `dielectric-spectroscopy`, `stimuli-responsive-autonomous-materials`, each routed from its hub and `science-hub`.
- Targeted review of the research-facing skills and agents: corrections, cross-links and routing fixes.
- Behaviour change in `experiment-designer` scripts: `doe_generator.py` fractional design is now a balanced 1/L fraction and raises on other inputs; the central-composite default axial distance is `(2^k)^(1/4)`; `power_analysis.py` two-sample n uses the noncentral t. Regression tests added.
- Routing: the prompt hint covers the new topics, `correlation-analysis` routes XAS, the synthesis and dielectric branches come before the general vitrimer branch, and four agents name the new topics or skills.

## v4.1.0 (2026-12-22)
### agent-standards: float64, complex128 and int64 mandatory
- New SC-13 to SC-16 (SC-16 covers stored results) and user-level U-31: scientific computation, tests included, runs in float64, complex128 and int64; narrower types only with the user's explicit authorization for a named component, plus a float64 reference and a disclosed error.
- JX-09 is now a MUST (enable x64), with new JX-17 and JL-15 and amended JL-03, JL-04 and MX-02. The Float32 genericity probes were replaced by `Float64`/`ComplexF64`/`BigFloat` ones.
- Evidence: 30 of 30 JAX probes pass from `agent-standards/uv.lock`, and the device probe and the Julia GPU probes also ran on an RTX 4090. `tests/julia` now has a committed `Manifest.toml` (BenchmarkTools compat lowered from 1.9, which the registry does not have, to 1.8) and its CPU probes pass; the GPU probes ran only in a scratch environment. `VERSION` is unchanged; installed copies need `scripts/install.py` to pick up the new rules.
### science-suite, research-suite, dev-suite: skills follow the 64-bit rule
- Scientific skills no longer recommend narrower types. Fixed: `julia-gpu-kernels` (Float64 examples, `CuArray(A)` instead of `cu(A)`, the "prefer Float32" checklist item), `sciml-modern-stack` (Lux parameters widened with `f64`, Float64 UDE example), `julia-hpc-distributed`, `ml-force-fields` (MACE `--default_dtype="float64"`), `nlsq-core-mastery`, `chaos-attractors`, `correlation-computational-methods` (XPCS correlator memory and accumulation in float64), `jax-julia-interop` (x64 must be enabled before `dtype=jnp.float64` takes effect), `zarr-cloud-arrays` (computed arrays in float64, raw detector frames keep their dtype), three agent files and the research-suite dtype policy and prototype templates.
- 11 deep-learning skills keep their mixed-precision and quantization content and gain a one-line note: reduced precision needs the user's explicit authorization for a named component, a float64 reference comparison and a disclosed error, and models of scientific quantities run in float64. The JAX mixed-precision sections carry the same note.
- Checked: the edited Julia GPU kernels ran in Float64 on an RTX 4090 (relative error 1.2e-16) and a Float64 Lux/UDE solve ran in the `@sciml` environment. Not run: the numpyro example scripts (numpyro is not installed here), so the `int32` arrays in `capture_recapture.py` and `hmm_enum.py` are unchanged.
### dev-suite: herdr-* skills checked against live tools
- Trigger evals run (7 cases, 3 runs each, all pass; a one-run rerun with traces showed each case fired its own `dev-suite:herdr-*` skill, none fired on the small-edit case).
- jev-skill-router re-measured on the working-tree catalogue (109 skills, `jev-1.14.0`, 70 intents): 31 of 35 correct on the tuning half and 26 of 35 on the held-out half, no wrong or needless route. The two "plan, build and ship" intents end in `REVIEW` because no skill does both. Thresholds unchanged.
- Run live in the Herdr GUI (scratch repository): plan and build modes with real Codex reviewers, an omp failover, `tested`, a task sign-off, a ship refusal, and the `herdr-review` Codex launch block. omp ran on a retired fallback model (`410 Gone`) because its API key was missing from the terminal, so no omp review finished. Not run: anything in the TUI series (cluster only), `agy`, a push, a PR or MR.
- omp: optional `HERDR_FLOW_OMP_MODEL` adds `--model=<value>`; unset, omp keeps its own default. The `410 Gone` seen live was a fallback: omp's default (`google/gemini-4-hydrogen`) needs `GEMINI_API_KEY`, which `hc` terminals do not inherit from `.zshrc`. With the key present and no `--model`, omp ran on Gemini 4 Hydrogen.
- Docs: failure-modes gains a "model gone" row and a verified-live section; the skills say to run the script from inside the repository.
### dev-suite: three-brain-* and two-brain-* skills removed
- Removed `three-brain-gui`, `three-brain-tui`, `three-brain-flow`, `two-brain-gui`, `two-brain-tui` and `two-brain-flow`. The `herdr-plan`, `herdr-build` and `herdr-review` skills and their `herdr-tui-*` twins replace them: "ask codex", "second opinion" and "cross-check" now route to `herdr-review`, and plan-to-PR delivery is `herdr-plan` followed by `herdr-build`.
- Registered skills go from 26 back to 20. `test_two_brain_scripts.py` became `test_herdr_scripts.py` and now runs the herdr-* self-checks, which `make verify` did not run before.
### dev-suite: herdr-plan, herdr-build, herdr-review and the herdr-tui-* twins
- Six new skills, registered beside the brain skills, which are unchanged. `herdr-plan` turns a task into a spec and plan with `superpowers:brainstorming` and `superpowers:writing-plans` in a worktree, reviews them until ready, and opens a PR or MR. `herdr-build` runs the plan task by task and reviews, debugs and fixes each task until every agent confirms it. `herdr-review` reviews, verifies, debugs and cross-analyses an existing change.
- The roster is Claude plus Codex. `agy` and `omp` join only when the prompt names them, in both the GUI and the TUI series. Every reviewer gets the same full lens, so extra reviewers give independent second opinions. Other names are refused for now.
- The GUI series runs through `hc`; the TUI series through the `herdr` CLI, with heavy tests sent to the cluster scheduler.
- Checked offline with fake CLIs only; nothing has run in a live Herdr GUI or TUI. The jev-skill-router calibration has six new labelled intents but was not re-measured.

### dev-suite: three-brain-gui and three-brain-tui restored
- Both are back alongside `two-brain-gui` and `two-brain-tui`. Removing them was a mistake.
- "ask codex", "second opinion" and "cross-check" route to three-brain; two-brain loads only when Codex alone or two-brain is asked for.
- The restored skills gain the later two-brain fixes: 20-round limits, and an assessment-only request edits nothing.
- The jev-skill-router calibration was measured without the two restored catalogue entries.

### daily-research-journal
- Fixed: a second `read` could overwrite another paper's captured text; a DOI merely cited in a summary could become a paper's identity; cut records sharing a title were merged; `<sup>`/`<sub>` were flattened (`10^3` read as "10 3"); papers filed under a publisher URL could be filed again; failed searches and new versions of filed papers went unreported.
- `plan` now refuses leftover template text and empty sections (the user's "Journal reflection" is exempt).
- Added priority A/B/C criteria and the two-distinct-works rule for cross-paper statements.
- Checked against the stub engine only; no run against a real claude-obsidian checkout or a live NetNewsWire.
### dev-suite: eng-feature-dev tightened after a two-brain cross-analysis
- Actions now hand work to each other through `docs/features/<feature>/plan.md` and `validation.md`; `deploy` stops if either is missing, pending, failing or stale (a checksummed list of the validated inputs no longer matches). The argument grammar, defaults and the `tdd`, `reproducible` and `deep` orderings are spelled out.
- Gates have numbers: MCMC needs R-hat ≤ 1.01, ESS ≥ 400, BFMI ≥ 0.3 and no divergences, not just logging; gradient checks use a step sweep; reproducibility reruns in fresh processes. A failed gate stops after three attempts, and any Step 9 change reruns Steps 7 and 8.
- `quality-specialist` is read-only and runs in the background, so this session now writes `plan.md` and `validation.md`. Four unrouted science-suite agents are added to the Step 4 table, `/benchmark` gets its required `--target` and `--backend`, and the unused `ScheduleWakeup` grant is dropped. The `description` is unchanged.

### dev-suite: jev routers, live experiments
- Five open questions were tested with about 1,700 live requests, one change per arm, against fresh baselines (`jev-skill-router/references/experiments.md`). Proposed and implemented, pending review: a reworded `need` question for the skill router (fresh and new intents 44 to 49 correct of 57, none wrongly routed), a `pair` threshold (default 0.90; off for the agent router, which gains nothing from it) that routes the top skill when it and a near-duplicate carry that much probability together, and a `review_kind` field (`unclear` or `uncovered`) on `clarification_required` results, so a caller asks the user only when the goal is unclear. Rejected: a reworded `need` for agents, splitting the review choice, longer first-stage descriptions, and one request for a small catalogue.
- The shortlist misses reported earlier (`graphify`, `performance-optimization`) did not reproduce on a 112-skill catalogue; both rank first.
- New: `scripts/experiments.py` (live arms and an offline report), two labelled sets, and the raw replies as `references/experiments/replies.tar.gz`. Selftests: skill router 55 checks, agent router 54.

### dev-suite: jev-skill-router and jev-agent-router hardening
- A reply whose `choice` was a list or object crashed `ask()` with a `TypeError`; it is now `UNAVAILABLE` (`invalid_response`) in both routers.
- An excluded catalogue entry no longer hides a symlinked alias of the same file, in both catalogues.
- `calibrate.py sweep` refuses replies saved for a different label set or past the last label and reports how many labelled intents have no reply; the check is shared with `compare` and `collect`. A reply saved before hashes were recorded (the bundled `calibration-raw-exclude.jsonl`) is matched by index alone. `collect` also refuses to resume into a file written for a different catalogue size, so a filtered and an unfiltered collection cannot mix.
- `calibrate_agents.py collect` takes `--no-edit-tools`, so a calibration can match a filtered catalogue.
- `jev-agent-router` now advises routing without `--no-edit-tools` for ordinary read-only work (the filter also hides `julia-implementer`, whose description supports read-only audits) and stating "report only" in the agent's prompt.
- `jev-skill-router` design notes show the shipped thresholds (`review` 0.60, `need` 0.55, `fit` 0.25) and SKILL.md distinguishes `sweep` (tunes) from `compare` (fixed replay).
- Selftests: skill router 41 checks, agent router 53.
- Open, each needs new live replies: the `need` question wording (a correct choice scored 0.28 to 0.51 on `need`), near-duplicate hub skills splitting probability, separating "unclear goal" from "no skill covers this", why two routable skills missed the shortlist, and a one-request path for small catalogues.

### dev-suite: jev-agent-router
- New registered skill. Asks TypeSafe Jev which installed subagent should take a task or one part of a plan, and returns `ROUTE` (agent, tools, model), `NO_AGENT`, `REVIEW` or `UNAVAILABLE`. It imports the Jev transport, reply checks and threshold gates from `jev-skill-router`; only the catalogue (enabled-plugin, project and user agents), the question wording and the `review` default are new.
- Agents whose description says "never standalone" (the `/review-pr` passes) and the built-in agents are not ranked. `--no-edit-tools` drops agents that hold `Write` or `Edit`.
- Registered skills go from 20 to 21. `selftest_agents.py` (53 checks, fake Jev, no network) runs under `make verify`.
- Calibrated on 43 labelled agent intents plus 24 fresh ones (`jev-agent-router/references/calibration.md`). Jev's choice was always an acceptable agent on a routable intent (one uncovered request picked an agent that only the `confidence` and `probability` gates stopped, so those stay), but the skill router's `review` 0.60 sent 10 of 32 clear delegations to `REVIEW`; `review` is now 0.85 for this skill (fresh set 21 to 23 correct of 24, no wrong route). The other six thresholds are unchanged, and `calibrate_agents.py` collects the replies.
- `jev-skill-router`: its thresholds are unchanged; `calibrate.py` gains `compare` (score a whole set under fixed thresholds) and `collect` no longer records or hides a failed request (it exits 1, and its default output follows `--set`). The 25 fresh intents (`calibration-set-fresh.json`) scored 21 correct with no wrong route, and no candidate change met the rule of two more correct intents (`jev-skill-router/references/design.md`).

### Routing: fewer overlapping hubs, two commands become skills
- science-suite: `julia-mastery` and `python-development` are no longer registered hubs. They are demoted, not folded in: each stays as a sub-skill reached through `julia-language` or `research-and-domains` (two hops), keeping its own links. `research-and-domains` already linked all 5 of `python-development`'s sub-skills; `julia-language` shared 10 of `julia-mastery`'s 23. 23 -> 21 science hubs.
- dev-suite: `/git-branch` and `/code-review` are skills now, typed the same way. Each loads one reference file per action or mode instead of the whole command (`git-branch`: 18.5k characters before, about 2.5k plus one action file now). `code-review` merges the command with the former `code-review` sub-skill, which ends the shared name. 14 -> 12 dev commands, 11 -> 13 dev hubs.
- `/replicate` and `/paper-implement` name cross-suite agents in full (`science-suite:jax-pro`, `dev-suite:quality-specialist`).
- science-suite session start probes Julia with `julia --version` (about 20 ms) instead of starting the runtime (about 250 ms).
- Not measured: whether triggering changed. No prompt eval was run.

### Routing: six more commands become skills, cross-routing fixes
- `/docs`, `/eng-feature-dev`, `/fix-commit-errors` (dev-suite), `/md-sim`, `/benchmark` (science-suite) and `/lit-review` (research-suite) are skills now, typed the same way. `docs` loads one reference file per action. `fix-commit-errors` absorbs the `iterative-error-resolution` sub-skill: `engine.py` lives in its directory and the old sub-skill text is `references/error-patterns.md`.
- `/commit` and `/fix-commit-errors` are user-invoked only (`disable-model-invocation: true`); both commit, and the second pushes.
- `/eng-feature-dev` is rewritten as the scientific workflow its description promised: it dispatches science-suite and research-suite agents by framework and feature, and falls back to the session when those plugins are absent.
- Commands that route to a slash-only sub-skill give its Read path. Hubs list the workflow commands they own. `/analyze-data`, `/workflow-automate` and `/smart-debug` pick the sub-skill by data type, platform or failure type.
- Hub descriptions: `ml-and-data-science` and `simulation-and-hpc` no longer claim a peer hub's triggers; `architecture-and-infra` covers legacy modernization and `dev-workflows` covers config cleanup; plugin-validation and general-debugging claims that no skill backed are removed.
- Agents: `permissionMode` removed from four science-suite agents (ignored for plugin agents); `color: magenta` is `purple` on four agents (Claude Code 2.1.346 has no magenta subagent colour).
- Counts: 13 registered commands, 46 registered skills, 176 sub-skills (dev-suite 9 commands and 18 registered skills, science-suite 2 and 23, research-suite 2 and 5).
- `jev-skill-router` calibration re-measured on the new catalogue: thresholds unchanged, `md-sim` accepted for the GROMACS intent.
- Not measured: whether Claude's own triggering changed. No prompt eval was run, and `/eng-feature-dev` has not been run end to end.

### research-suite: new `daily-research-journal` skill
- Slash-only skill (`/research-suite:daily-research-journal [setup | preview | catchup | status | review]`) that catches up on journal RSS feeds in NetNewsWire, screens new articles against 40 research topics, and files evidence-graded paper notes plus a dated digest into an Obsidian vault. Registered as a fourth research-suite skill (39 -> 40 registered skills).
- It depends on two projects this marketplace does not ship: the `netnewswire-mcp` server (macOS) and the `claude-obsidian` plugin. Every vault write goes through the claude-obsidian engine as one inspected, hash-approved transaction; the skill writes no vault file itself and refuses to run on a vault that is not adopted.
- `scripts/drj.py` (standard library, Python 3.11+) retrieves one feed per call, repairs records that the server's unescaped `|` and line-break serialisation shifts or cuts, matches topics with word-boundary acronyms, deduplicates by DOI, arXiv id or PII against the vault's source ledger, spends a read budget, and builds the transaction. A metadata-only record gets no paper note.
- The vault path, engine location and feed allowlist are set by `setup` and kept in `~/.config/daily-research-journal/`; the plugin holds a template only.
- Checks: `scripts/drj_selftest.py`, 97 checks, with a fake NetNewsWire server and a stub engine (run by `make verify`), and the same 97 against claude-obsidian 3.1.0 when `DRJ_TEST_ENGINE` is set. Not run: a live NetNewsWire, a real vault. The date layout NetNewsWire returns and whether a script may start its server on macOS are unverified.

### dev-suite: flow scripts resume after `clean` and stop before a useless push
Both `two-brain-flow` and `three-brain-flow`, found by the skill's eval runs and a Codex review:
- `flow.sh worktree` puts the worktree back on the kept branch when `clean` removed it. Before, it printed the removed path and exited 0.
- `flow.sh worktree` on an existing worktree checks the plan again: a plan or request edited after sign-off needs `--unreviewed-plan` once, and the pull request says so.
- `ship` and `push` refuse an `origin` that is a local path before pushing, since no pull request can be opened there. Set the `*_BRAIN_FLOW_FORGE` setting to override.
- When the host refuses the pull request, `ship` now closes its reviewer terminals, and the run records the push.

### dev-suite: new `two-brain-flow` skill
- Plan-to-PR delivery in Herdr GUI with Claude and Codex only. It is `three-brain-flow`'s workflow without `agy` and OMP: Codex is the one read-only reviewer of the plan and the code, with both review lenses in one prompt.
- No failover: `flow.sh mark` records why Codex could not review, the round can only be ruled blocking, and the pull request says the round had no independent review.
- Own script, run folders (`~/.cache/two-brain-flow`), settings prefix (`TWO_BRAIN_FLOW_`) and terminal names; `three-brain-flow` is unchanged apart from a pointer in its description.
- dev-suite now registers 15 hub skills (39 in total).
- Checked with 86 offline script tests (fake CLIs) and, live, a full run with a real Codex reviewer (scratch repository with a local remote, 2026-12-13): plan and code rounds, the folder-trust prompt, `worktree`, `tested`, `mark` in an open round, and `ship` up to and including its push. Not run live: opening or updating a pull request (`gh`), the `push` command, and the GitLab path.

### dev-suite: `herdr-flow` renamed to `three-brain-flow`
- The skill, its folder and `/dev-suite:herdr-flow` are now `three-brain-flow`. The workflow is unchanged: Claude leads, Codex and one of `agy` or OMP review.
- Breaking for existing setups: settings are `THREE_BRAIN_FLOW_*` (were `HERDR_FLOW_*`), the settings file is `~/.config/three-brain-flow/env`, run folders are under `~/.cache/three-brain-flow`, and reviewer terminals carry the label `owner=three-brain-flow`. Runs started under the old name are not picked up.
- Terminal names keep the `hf-` prefix, so they stay distinct from `two-brain-flow`'s `tf-`.
- Entries below this one keep the old name.
- Gate fixes in both flow scripts, found by a Codex review of this change: `collect` reads only a terminal dispatched for the same run; a plan sign-off covers `request.md` as well as `plan.md` and is rechecked by `worktree`; a round voided by a moved target stays void; `tested` refuses uncommitted files and keeps argument boundaries (one argument is still a shell line); `ship` and `push` refuse a worktree that is not on the flow branch; the unreviewed-commit count starts at the last clean code ruling; a test run during which HEAD moves is not recorded; `ship` and `push` send the checked commit, not the branch as it is by then; `clean`, `ship` and `mark` leave another run's reviewer open; `mark` rejects a state that is not one word; `tested` records nothing when the run changes the tree; `worktree --unreviewed-plan` also covers a plan edited after sign-off; a terminal that will not close is reported, not claimed closed; the clean-tree check counts untracked files whatever git is set to show, and a git failure never reads as clean.

### Agent standards package
- New `agent-standards/` folder: the `scientific-agent-standards` package (1.0.0-rc.3), separate from the plugins. It is not a plugin and registers nothing in any `plugin.json`.
- `agent-standards/scripts/install.py` adds the rules to user-level files (Claude Code, Codex, Antigravity; OMP on request) and to a repository's `AGENTS.md` and `CLAUDE.md` as a marked block. Existing content is kept; a missing file is created; `--remove` and `rollback <stamp>` undo it. Dry run by default.
- CI and `make test` run the package's installer and validator tests (79). Its JAX and Julia probes are not part of MyClaude's checks.
- Guide: `docs/guides/agent-standards.rst`.
- Not verified: that each tool loads the installed files (manual checks in `agent-standards/tests/agent-loading/`).

### dev-suite: `jev-skill-router` ranks one code-review skill
- When `dev-suite:code-review` is in the catalog, four other code-review skills (`code-review-and-quality`, `mattpocock-skills:code-review`, `superpowers:requesting-code-review`, `ponytail:ponytail-review`) are left out of the ranking. With all five present the best one got probability 0.54 and the request stayed `REVIEW`; with one it got 0.79 to 0.96 and routed.
- The four are ranked again when `dev-suite:code-review` is absent, excluded or already loaded.

- `need` 0.70 -> 0.55, `review` 0.50 -> 0.60, `fit` 0.65 -> 0.25, tuned by the new `scripts/calibrate.py` on the tuning half of 60 labelled intents (111-skill catalogue, `jev-1.14.0`).
- Held-out half: 17 -> 21 of 30 correct, with no wrong or needless route before or after. Stage 1 kept an acceptable skill for all 38 routable intents.
- Scores vary by 0.03 to 0.08 between runs; near-duplicate skills still cause `REVIEW`. Labels were written by the skill's author. Details in `references/design.md`.
- `calibrate.py collect --exclude` leaves skills out of a run. With four of the five code-review skills excluded, 48 of 60 intents were correct against 47, at the same thresholds.

### dev-suite: new `jev-skill-router` skill
- Advisory skill selection through TypeSafe Jev, a decision model, registered as a hub and routed from `dev-hub`. `scripts/route.py` lists the skills the current agent can load (enabled plugins, project and user skills, minus any the model cannot invoke), asks Jev to rank them in parallel batches, checks a short list closely, and returns `ROUTE`, `NO_SKILL`, `REVIEW` or `UNAVAILABLE`.
- A failed or malformed reply is `UNAVAILABLE`, never "no skill". A request that looks like it holds a secret is not sent. A suggestion grants no permission and waives no workflow gate.
- Standard library only; needs a `TYPESAFE_API_KEY`. Question wording and thresholds are adapted from jev-agent-skill-router (MIT) and are uncalibrated for this catalog.
- Tested offline with a fake transport (`scripts/drj_selftest.py`), plus one live request that confirmed the request and reply shapes.

### dev-suite: new `herdr-flow` skill for Herdr GUI
- Request-to-PR delivery, registered as a hub and also routed from `dev-hub` and `dev-workflows`: a cross-model reviewed plan, a build by the Claude lead in a git worktree, review-fix loops that run until Claude, Codex and the third reviewer all sign off (cap 20 rounds), and a draft GitHub pull request or GitLab merge request, which is then reviewed with `/dev-suite:review-pr`. It never merges.
- Four backends, three slots: Codex reviews for correctness; the structure reviewer is Antigravity `agy` or OMP, picked each round by model family, measured quota (`agy usage`) and availability, with one failover per round. A substitute reviews from scratch.
- `scripts/flow.sh` keeps the run state and enforces the round caps, reviewer selection, the failover budget and the ship gate (every reviewer `READY` on the exact commit, passing tests there). Substitutions and lost review coverage are written into the PR body.
- Run live once on a scratch repository with real Codex and `agy` reviewers (plan and code rounds, ship gates). Fixed from that run: `agy` is now launched with a pinned Gemini model (`HERDR_FLOW_AGY_MODEL`), because its saved default can be a Claude model, the author's own family; folder-trust dialogs are documented; `ship` reports a missing `origin` remote.
- Still not run live: failover, the OMP launch line, a push, a PR or MR, and the GitLab path.

### dev-suite: `three-brain` skills become `two-brain-gui` and `two-brain-tui`
- Renamed: `/dev-suite:three-brain-gui` and `/dev-suite:three-brain-tui` no longer exist. Claude leads and Codex is the only auditor; Antigravity `agy` and OMP are removed from both skills. `herdr-flow` still uses them.
- Codex now covers both lenses (correctness, and structure and contracts). The cross-examination between two auditors becomes one challenge pass to Codex. A round with no Codex reply ends the loop instead of continuing with the other auditor.
- Run directories move to `~/.cache/two-brain-gui` and `$SCRATCH/two-brain-tui`; the TUI pane record is `two-brain-panes`.
- Not measured: triggering of the new descriptions, and the Jev calibration set was relabelled, not re-run. `two-brain-tui` was not run (HPC only).

### dev-suite: new `three-brain-gui` skill for Herdr GUI
- Separate from `three-brain-tui`, which stays the Herdr TUI skill for supercomputers. For a laptop or desktop: Claude leads; Codex (correctness) and Antigravity `agy` (structure and contracts) audit a frozen diff through `hc`.
- Auditors are fresh child terminals started read-only (`codex --no-daemon --sandbox read-only` with hooks, connectors, plugins, web search and MCP servers switched off; `agy` with per-session deny rules for writes, commands, MCP and URLs). The skill shares no files with `three-brain-tui`.
- Fixed after review: the launch block stops when a prompt file or a readable MCP server list is missing; each reply carries its own numbered markers; the freeze is checked again after tests; run folders are unique; the fingerprint covers assume-unchanged and skip-worktree files.
- Both `three-brain` skills now re-review after fixes: Review and Verify until a round confirms no CRITICAL or HIGH finding (3 rounds at most), Debug until zero confirmed bugs with tests passing (10 rounds at most).
- For code, the lead adds its own pass with `code-review`, `systematic-debugging`, `diagnosing-bugs` or `smart-debug` when installed (`references/lead-skills.md`).
- Fixed after a code review of both skills: every Debug round rewrites the failure log, run paths with spaces work, the round limit and tree-check stop rules are explicit, and the lead's own pass no longer stops or disappears on committed branches or without `mattpocock-skills`.

### dev-suite: `three-brain-tui` rebuilt for Herdr TUI and HPC
- Renamed from `three-brain`: `/dev-suite:three-brain` no longer exists.
- OMP replaces Agy. Claude leads; Codex (correctness) and OMP (structure and contracts) audit a frozen diff in Review, Verify, Debug and Cross-analysis modes.
- Spawned auditors start restricted (`codex --no-daemon --sandbox read-only` with hooks, connectors, plugins, web search and MCP servers switched off; OMP's built-in tools limited to `read,grep,glob`, plus `--only-mcp` and `--no-lsp` where the installed version has them), and a tree fingerprint, now including branches and worktrees, checks every run. Tests run before the diff is taken. These launch restrictions have not been run on a cluster.
- Cluster rules: scheduler jobs for tests, run files on a shared filesystem, no `/tmp` hand-offs.
- Fixed after a later review: a failed prompt now shows its own exit code, OMP gets only the flags `omp --help` lists, and the same freeze, marker, run-folder and fingerprint fixes as the GUI skill apply.
- Removed: Team mode (dev and content teams) and Agy's multimodal and long-context routes.
- Auditors are always fresh restricted panes; an existing pane is never prompted, and the pane discovery script is removed.
- Fixed after review: the tree fingerprint now covers untracked and ignored files; pane cleanup is scoped to host, Herdr server and lead pane; PBS, Grid Engine and LSF jobs are recognized; more secret file names are kept out of the diff; unrelated edits no longer block the freeze.
- Removed: the `subagent_stop.py` fabricated-review check. It only saw subagent transcripts, which this skill no longer uses.

### research-suite: research-spark rebuilt as a 9-stage pipeline behind one hub
- Nine artifact-gated stages replace the old core-plus-extension layout: primitives, relationship map, candidate ideas, two-pass literature, weighted ranking, seven-component argument, three-aim architecture, minimum viable evidence, eight-perspective adversarial review. Theory (`theory-scaffold`) and prototype (`numerical-prototype`) are optional tracks, and the old stage 4-8 numbers and artifact names are gone.
- `research-spark` is the only registered pipeline skill. The seven stage skills are hidden sub-skills (`disable-model-invocation: true`) that the hub loads by path. The hub jumps to the stage a request needs ("has this been done", "which idea should I pursue", "poke holes in my plan", "derive the equations"). Registered research skills go from 10 to 3 hubs (14 sub-skills); marketplace totals go from 42 hubs and 169 sub-skills to 35 hubs and 176.
- Mechanical checkers per stage, plus `workspace_check.py`, which must exit 0 before `proposal_draft.md` is assembled. `_state.yaml` schema 2; shared `live_text`, `state_io` and `uncertainty` helpers; the SubagentStop hook reads the same `stages_completed` grammar.
- Jump rules cover finished stages whose checker fails, skipped stages (logged under `overrides`, never counted complete), re-entry notices, track entry conditions, and hand-off of someone else's manuscript to `scientific-review`. Tested with 14 simulated first-turn prompts against fixture workspaces.

### Fixes
- Ruff SIM102 in `science-suite/.../nlsq-core-mastery/scripts/diagnose_optimization.py`, which had kept the CI lint job red.
- `make lint` ignored a `ruff` failure when `mypy` passed, so `make verify` could report success on code CI rejects. The fallback used without `uv` had the same fault.
- `three-brain-tui`, from a second review: the tree comparison is no longer truncated; the fingerprint refuses to run without GNU `stat`; `JOB_ID` counts only on Grid Engine; the pane record is tab-separated; pytest runs the shell self-checks.
- `docs/integration-map.rst` and the scientific-workflows guide described the old research-spark layout and stale sub-skill counts; the `pyproject.toml` description counts are corrected.

## v4.0.6 (2026-10-13)

- `make validate` is warning-free: `category` moved from `plugin.json` to the marketplace entries (the loader and `make plugin-count` read it there; `metadata_validator.py` treats it as optional), five ignored `marketplace.json` metadata fields removed, `review-pr` gained a usage example, and three bare code fences in `code-review` and `code-reviewer` got a language.
- Fixed the CI lint failure on 2c543c0 (`re.M` alias in a hook test).
- Docs sync: corrected model tiers in `docs/suites/science-suite.rst` (`jax-pro`, `julia-pro`, `pinn-engineer`, `ml-expert` are sonnet), the cheatsheet and science README tier counts, the prompt-hook description, and agent/command rows that name `julia-implementer`, Zarr/HDF5 conversion, `/code-review` and `/test-generate`.

## v4.0.5 (2026-10-13)

### All plugins: tuned for Opus 5.5, Sonnet 5.5, Haiku 5.5 (Fable 5.1 as advisor) and token economy
- Session listing: Claude Code discovers every `skills/*/SKILL.md` (the `plugin.json` `skills` list only adds paths) and lists every name, sharing a budget of about 1% of the context window with descriptions dropped first for the least-used skills. After 4.0.4 removed `disable-model-invocation` everywhere, all 211 skill names were listed each session (about 2.1k tokens), which alone overflowed a 200k-context budget and left no room for hub descriptions. The flag is restored on the 167 sub-skills that hubs reach by path; the 42 hubs (and none other) stay model-invocable. Listing is now 44 entries, about 0.4k tokens of names.
- Removed all 38 agent `skills:` preloads (20 agents). Each preload injected a hub's full text into every new subagent instance; agents now read the skill they need by `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` and list their routing hubs under Related Skills. Per dispatch, tokens from agent body plus preloads fall from about 3.6k to 1.1k on average (for example `statistical-physicist` 7.4k to 1.6k). `research-practice` and `correlation-analysis`, kept visible only for preloading, are now hidden too. Test added: agents may not preload skills.
- Fixed unparseable YAML frontmatter in four skills (`debugging-julia`, `developing-julia-package`, `documenting-julia-package`, `jax-julia-interop`: a plain description containing `: `); new invariants check frontmatter parses for every skill, agent, and command, and that only hubs (and agent preloads) are model-invocable.
- Agent `effort` set per role instead of `high` everywhere: Opus 5.5 theory, audit and design agents stay `high`; numerics-critical Sonnet agents (`jax-pro`, `julia-pro`, `pinn-engineer`, `simulation-expert`) `high`; other code-writing Sonnet agents `medium`; `documentation-expert` (Haiku) `low`. The six `/review-pr` fan-out agents are untouched (upstream parity). Fable 5.1 is not pinned to any agent.
- 19 agent bodies rewritten for current models: removed self-check checklists, step-by-step frameworks, percentage-target "principles", and code that duplicates named skills. Agent bodies about 46.7k to 29.3k tokens in total (-37%); agent descriptions about 3.1k to 2.5k. Delegation tables, "When to invoke", "Related Skills", version blockers, and protocols kept; an independent review restored small facts and corrected three factual errors.
- `UserPromptSubmit` routing hint (dev-suite, science-suite) is now conditional: it fires only when the prompt matches a registered hub's domain, names just the matching hubs, and repeats a hub at most once per 12 prompts (was a ~120-token reminder on every prompt, naming two hubs that are not registered and claiming hubs were slash-only). Science session-start progress cap 1500 to 500 characters.
- Tests: hook tests rewritten for the conditional contract; agent frontmatter YAML check now covers research-suite; READMEs describe the 5.5 tiers, effort policy, and Fable's advisor role.
- Trigger routing: look-alike hubs (`julia-language`/`julia-mastery`, `deep-learning`/`deep-learning-hub`, `statistical-physics`/`-hub`, `machine-learning`/`ml-and-data-science`, `python-development`/`research-and-domains`), agents (`julia-pro`, `julia-ml-hpc`, `quality-specialist` → `julia-implementer`; `python-pro` now owns Zarr/HDF5 conversion jobs) and commands (`code-review`/`review-pr`, `run-all-tests`/`test-generate`) name each other in their descriptions. `julia-language` now triggers on package creation, docs, exports, and audits. Descriptions no longer point at hidden skills (`scientific-review`, `research-and-domains`, `time-series-analysis`). `zarr-cloud-arrays` now names its lead agents (`python-pro`, `julia-pro`) and the `ml-and-data-science` hub lists `python-pro`; `julia-implementer` triggers on CI and is named by `ci-cd-pipelines`; hook patterns cover Julia package and chunking terms. Tests: `TestTriggerRouting` (structure and skill/agent/hub links).
- Hub hand-offs: three science-suite hubs routed to hidden skills in a sibling suite (`research-paper-implementation`, `research-practice`, `error-handling-patterns`, `modernization-migration`), which cannot be read by path or invoked; they now route to the sibling suite's hub. The loading note in 55 hubs no longer claims sibling suites share a relative path. `routing_checker.py` fails on cross-suite hidden targets, on hubs that route to hidden skills without the loading note, and on two hubs that route to each other. `statistical-physics-hub` and `advanced-simulations` no longer point at each other: rare events route straight to `rare-events-sampling` (a rare-event prompt now takes hub then skill, not hub, hub, skill) and `advanced-simulations` no longer claims rare-event sampling in its description.
- Tooling: new `tools/validation/marketplace_validator.py` (versions, listed paths, unlisted agents/commands, release note) and `routing_checker.py` (YAML, description cap, hidden-skill references, look-alike pairs, preloads), both run by `make validate` together with `claude plugin validate`. Fixed the marketplace entry for `science-suite` (missing `julia-implementer`, `analyze-data`, `run-experiment`) and its stale release note. Hook commands in all three `hooks.json` quote `${CLAUDE_PLUGIN_ROOT}` so install paths with spaces work.

### science-suite: Julia package-engineering skills and `julia-implementer` agent
- Adapted 11 skills from AtelierArith/atelier-arith-julia-development-skills (MIT; see `plugins/science-suite/THIRD_PARTY_NOTICES.md`) under the `julia-language` hub: `generating-`, `developing-`, `testing-`, `documenting-`, `auditing-julia-package-practices`, `fixing-julia-exports`, `precompiling-`, `profiling-julia-performance`, `debugging-julia`, `creating-julia-app`, `using-juliacheck`. Version-gated: workspace/`[sources]`/`[apps]` options only when `[compat] julia` allows them.
- New sonnet agent `julia-implementer` leads those skills (package lifecycle); `julia-pro` keeps SciML/modeling, `julia-ml-hpc` keeps ML/GPU/HPC.
- Refreshed GitHub Action pins (`checkout@v7`, `setup-julia@v3`, `cache@v3`, `codecov-action@v7`) in the Julia CI skills.
- New `zarr-cloud-arrays` skill (routed from `ml-and-data-science`): chunk and shard design, safe parallel writes, NetCDF/HDF5 migration, with Python and Julia references run against zarr-python 3.4 and Zarr.jl 0.11.
- `zarr-cloud-arrays` XPCS: `references/xpcs.md` (APS 8-ID-I layout from the pyXpcsViewer key map, conversion quirks, 60-file recipe) and `scripts/stack_across_files.py` (stack a result such as g2 across per-file groups, ordered by timestamp, loud about files that do not fit). `h5_to_zarr.py` now stores fixed-length HDF5 strings as Zarr UTF-8 text (no unstable v3 dtype), flags empty files, and fixes shard edges that were not chunk multiples.
- `zarr-cloud-arrays` token trim: description 707 to about 430 characters, `SKILL.md` about 2,360 to 1,360 tokens, `hdf5.md` 2,750 to 1,600, `xpcs.md` 1,510 to 1,100 (an XPCS task loads about 38% less skill text); the Julia HDF5 snippet moved to `julia.md`; converter stdout is now an aggregate plus only files needing attention (a 4-file run: 35 KB to 183 bytes), with full detail via `--report`.
- `ml-and-data-science` and `science-hub` descriptions now name Zarr and HDF5/NetCDF-to-Zarr conversion, so hub routing reaches `zarr-cloud-arrays` (a sub-skill, reached through its hub).
- `zarr-cloud-arrays` HDF5 route: `references/hdf5.md` (virtual-vs-rewrite decision, concept map, limits, HDF5.jl) and a tested `scripts/h5_to_zarr.py` converter (source-chunk-aligned output chunks, optional shards, fill values, dimension names, byte-for-byte verification, loud skips).
- Counts: science-suite 12 -> 13 agents, 114 -> 126 sub-skills; marketplace 26 -> 27 agents (17 sonnet), 157 -> 169 sub-skills, 199 -> 211 SKILL.md.

## v4.0.4 (2026-09-17)

### All plugins: remove disable-model-invocation from all skills
- Dropped the `disable-model-invocation: true` frontmatter field from all 195 `SKILL.md` files across dev-suite, research-suite, and science-suite. The flag forced every skill (hubs and sub-skills alike) to be slash-invocable only, blocking automatic model-driven routing.

## v4.0.3 (2026-09-17)

### dev-suite: adopt ecc:review-pr, ecc:code-review, ecc:config-gc
- New commands `/review-pr` (multi-agent PR review, 6-agent fan-out, report-only) and `/code-review` (single-pass review, local diffs + PRs, can publish via `gh pr review`) adopted at byte parity from the `ecc` marketplace, each with an appended "dev-suite Integration" section wiring in `quality-specialist` and the `code-review` skill. New sub-skill `config-gc` (garbage-collection audit for `~/.claude` setups) routed through the `dev-workflows` hub.
- 6 new agents adopted at byte parity as `/review-pr`'s fan-out passes: `code-reviewer`, `comment-analyzer`, `pr-test-analyzer`, `silent-failure-hunter`, `type-design-analyzer`, `code-simplifier`. `code-reviewer`'s auto-trigger description was narrowed (only file changed beyond byte-exact copies) to remove a collision with `quality-specialist`. All 6 later got `color`, `effort`/`memory`/`maxTurns`/`background`, "When to invoke", and "Related Skills" sections to match local agent convention, per a `plugin-dev:plugin-validator` audit.
- `context_budget_checker.py` gained an `AGENT_BUDGET_EXEMPT` set (scoped to `dev-suite/code-reviewer`) so the byte-exact-copy agent body isn't trimmed to fit the 10,000-char cap.
- Marketplace-wide counts: 20 -> 26 agents (dev-suite 6 -> 12), 17 -> 19 registered commands (dev-suite 10 -> 12), 156 -> 157 sub-skills (dev-suite 35 -> 36). Split now 8 opus / 16 sonnet / 2 haiku.

### dev-suite: restore /commit and /refactor-clean
- `commit.md` and `refactor-clean.md` retired to tombstone stubs (redirecting to external `commit-commands`/`code-simplifier` plugins) between v3.4.1 and v3.5.0, then deleted outright in a later cleanup. Restored the full v3.4.1 content, ported to the current command frontmatter schema (`allowed-tools` as a list, no `agents:`/`category`/`purpose`/`execution-modes` fields) and given a "Routes to" line for `test_every_command_names_an_agent_or_hub`: `/commit` -> `quality-specialist` via `dev-suite:data-and-security` -> `secrets-management` (secret-touching diffs only); `/refactor-clean` -> `code-simplifier` (standalone use, not the `/review-pr` fan-out pass).
- Marketplace-wide: 19 -> 21 registered commands (dev-suite 12 -> 14). Agent and sub-skill counts unchanged.

### dev-suite: consolidate merge-all + ccg-workflow's clean-branches/rollback/worktree into /git-branch
- Replaced `/merge-all` with `/git-branch`, one command with four actions covering a branch's full lifecycle:
  - `finish` (default) — reviews (via `/code-review` for the no-PR/MR path, `/review-pr` for the PR/MR path), commits, pushes, and merges: directly into main with no PR/MR open, or through rebase + a `gh`/`glab` platform merge if one is exists — then syncs main and cleans up the branch, its worktree, and its remote. `finish --all` reproduces `/merge-all`'s old sweep-every-local-branch behavior; the new default scope is the current branch only.
  - `clean` — merged/stale branch sweep, dry-run default.
  - `rollback` — interactive reset/revert with a reflog safety net, dry-run default.
  - `worktree` — structured worktree management (`add`/`list`/`remove`/`prune`/`migrate`), IDE integration, env-file migration.
  All four actions' content originates from the `ccg-workflow` npm package's `~/.claude/commands/ccg/{clean-branches,rollback,worktree}.md` (translated from Chinese, adapted to this repo's schema — no byte-parity constraint, unlike the `ecc` adoptions) plus a from-scratch `finish` action. `clean`/`rollback`/`worktree` first landed as separate commands, then were folded into `/git-branch` alongside `finish` once the combined lifecycle-command shape was clearer than four siblings.
  Skipped ccg-workflow's `verify-*`/`gen-docs` commands (hard Node.js runtime dependency via `run_skill.js`, redundant with `quality-specialist`/`/double-check`/`/code-review`) and its `spec-*` pipeline (depends on the external OpenSpec framework and ccg's own multi-model MCP orchestration).
- Fixed two stale "SEE ALSO" pointers to the now-superseded external `pr-review-toolkit` plugin (`quality-specialist.md`, `test-generate.md`), predating this suite's own `/review-pr`/`pr-test-analyzer`.
- Fixed `.claude-plugin/marketplace.json`'s `dev-suite` `agents`/`commands` arrays, discovered stale during this change: missing all 6 `/review-pr` fan-out agents and 4 commands (`review-pr`, `code-review`, `commit`, `refactor-clean`) from prior adoptions — `plugin.json` had them, `marketplace.json` (the actual install source) didn't.
- Marketplace-wide: 21 -> 21 registered commands (dev-suite 14 -> 14: -1 `merge-all` / +1 `git-branch`, net zero). Agent and sub-skill counts unchanged.

## v4.0.2 (2026-09-14)

### Model tiers: architect / contractor split
- Rubric: **opus** for research, planning, review/audit, theory, and subsystem explanation (architect); **sonnet** for agents that write and debug code (contractor); **haiku** only for mechanical doc generation. Recorded in `CLAUDE.md`, `README.md`, `docs/reference/agents.md`, `docs/reference/cheatsheet.md`.
- Re-tiered: `jax-pro`, `julia-pro`, `pinn-engineer` opus -> sonnet (they write JAX/Julia/PINN code; theory stays with `neural-network-master`, `statistical-physicist`, `nonlinear-dynamics-expert`); `ml-expert` haiku -> sonnet (writes sklearn/Optuna/MLflow code; gains `effort: high`); `quality-specialist` sonnet -> opus (read-only review/audit agent, no Write/Edit tools).
- Marketplace split now 8 opus / 11 sonnet / 1 haiku (dev-suite 2/3/1, research-suite 2/0/0, science-suite 4/7/1). `test_scicomp_redesign.py` tier assertions updated.
- `three-brain`, `research-spark`, `scientific-review` skills drop `disable-model-invocation: true` so Claude can load them via the Skill tool.

## v4.0.1 (2026-09-12)

Maintenance release — no new agents, commands, or skills. Component counts: 20 agents, 17 registered commands, 42 hubs -> 156 sub-skills (198 `SKILL.md`), 16 hook events.

### Routing & context budget
- 8 second-level routers demoted from `plugin.json` to sub-skills (science-suite 30 -> 23 hubs, research-suite 11 -> 10); all remain reachable via parent hubs. ~7.4k chars of always-loaded skill descriptions removed.
- Every command and agent now names its first routing hop; `command_file_linter.py` enforces it. `three-brain` trimmed to 62% of its skill budget.
- All 20 agent system prompts brought under plugin-dev's 10,000-char maximum (27% smaller); `context_budget_checker.py` now gates agent prompt size in `make validate`.

### Security (hooks)
- Hooks no longer inject untrusted strings (file paths, tool output, subagent text) raw into model context; review-file reads confined to cwd; SubagentStop reads the real payload field names.

### Tooling
- `metadata_validator.py` enforces routing reach; tautological skill-triggering metrics removed from `skill_validator.py`.
- `test_scicomp_redesign.py` reads the expected version from `pyproject.toml` — `plugin.json` versions are now checked against it by `make verify`.

### Docs
- Full resync against `plugin.json`, `hooks.json`, and SKILL.md routing links: `docs/suites/science-suite.rst` hub section regenerated (23 hubs); `analyze-data`/`run-experiment` documented as registered; hook-event counts corrected per suite (dev 7, research 4, science 5); stale 50/148, 30/107, 11/6 totals fixed across README, cheatsheet, guides, integration map.
- `CONTRIBUTING.md` make-target table generated from Makefile help comments (AUTO-GENERATED markers); `CLAUDE.md`/`RUNBOOK.md` describe what `make validate` and `make verify` actually check.

## v4.0.0 (2026-07-31)

### Breaking: Marketplace Redesign

- **agent-core retired**: Fully covered by ruflo-core/ruflo-swarm/superpowers/ecc's agent-* skills on the maintainer's install; plugin, its 3 agents, 6 commands, and 18 skill directories removed.
- **dev-suite trimmed** (9 -> 6 agents, 10 hubs -> 35 sub-skills): removed 15 unregistered commands, 3 unused agents, and 10 duplicate/stack-specific skills (frontend/mobile/GraphQL/Node/TypeScript/WebSocket, fully covered by ecc's per-language skills); 5 Python-tooling skills absorbed into science-suite. Surviving 6 agents repositioned to a scientific-computing scope.
- **science-suite expanded** (11 -> 12 agents, 29 -> 30 hubs -> 107 sub-skills): added `continuum-mechanics-engineer` agent + `continuum-mechanics-and-rheology` hub (FEM/FEA, constitutive equations, DMA/rheology, transient networks, nanocomposites); extended `statistical-physicist` with glass/collective-dynamics and physical-learning-systems skills; added a cross-cutting `graph-theory` skill; re-tiered `simulation-expert` (opus->sonnet) and `pinn-engineer` (sonnet->opus); corrected factually-wrong package recommendations (BifurcationKit blocked on Julia 1.12, PointProcesses.jl unavailable).
- **research-suite**: added SEE ALSO overlap framing against ecc/ruflo-goals generic research tools; wired `paper-implement`/`replicate` routing to the 4 new/extended science-suite specialists.
- **Marketplace-wide**: 20 agents (10 opus / 8 sonnet / 2 haiku), 15 registered commands, 51 hubs -> 148 sub-skills.

## v3.5.2 (2026-05-06)

### Marketplace & Consistency

- **Version synchronization**: Enforced absolute version consistency (v3.5.2) across all 4 plugins, marketplace manifest, project metadata (pyproject.toml, Makefile), and documentation
- **Documentation audit**: Updated all suite reference pages, cheatsheets, and integration guides to reflect the latest release
- **Metadata Alignment**: Synced version strings in `pyproject.toml`, `Makefile`, and `marketplace.json` for unified deployment

## v3.5.1 (2026-05-06)

### Routing & Expert Delegation

- **3-Layer Routing Audit**: Full routing audit across all 4 plugins; added fallback branches to all 34 routing trees to ensure expert agents are invoked for unmatched queries
- **Routing fixes**: Corrected wrong-route defects in `advanced-simulations` and `sciml-and-diffeq`
- **Agent Skill Array Expansion**: Updated agents (orchestrator, simulation-expert, neural-network-master, etc.) with expanded hub toolkit preloading on activation
- **Knowledge Graph**: Incremental graphify update: 3238 nodes and 4569 edges (+215 nodes and +338 edges from routing additions)

## v3.5.0 (2026-05-05)

### Science Suite — Scicomp Redesign

- **Agent model tier promotion**: `jax-pro` and `julia-pro` elevated from sonnet → opus (deep reasoning tier) to reflect their role as primary expert agents for GPU-accelerated scientific computing
- **Agent model tier demotion**: `ml-expert` demoted from sonnet → haiku (fast/simple tier) to align with its lightweight classical ML role
- **New agent — `pinn-engineer`** (sonnet): replaces `ai-engineer`; specializes in Physics-Informed Neural Networks (PINNs), BPINNs, NeuralPDE.jl, and MethodOfLines.jl
- **New agent — `sci-workflow-engineer`** (sonnet): replaces `prompt-engineer`; orchestrates end-to-end scientific computation workflows
- **New commands**: `/science-suite:md-sim` (molecular dynamics simulation) and `/science-suite:benchmark` (computational benchmarking) — both registered in `plugin.json`
- **Agent description trim**: 6 science-suite agent descriptions trimmed to ≤180 chars for context budget compliance

### Research Suite — Command Expansion

- **New commands**: `/research-suite:paper-implement`, `/research-suite:lit-review`, `/research-suite:replicate` — all three registered in `plugin.json` (research-suite goes from 0 → 3 registered commands)

### Dev Suite

- **New skill**: `three-brain` skill added with hub routing wired into `dev-workflows`
- **Command cleanup**: `commit` and `refactor-clean` commands unregistered from `plugin.json` (moved to skill-invoked / external plugin delegation); registered command count 12 → 10
- **Hub routing**: `dev-workflows` hub updated with routing for new agents and `three-brain` skill

### Agent Core

- **PreCompact hook**: priority skill logging added — logs active skills to context before compaction
- **Gemini WS-1 compression**: mode-flag gating applied across skill corpus; redundant hub routing prose stripped

### Tooling & Infrastructure

- **`.claudeignore`**: added for context pruning (excludes graphify outputs, test artifacts, cache dirs)
- **TDD test suite**: `test_scicomp_redesign.py` added covering v3.5.0 redesign invariants
- **Spec & plan docs**: `docs/superpowers/specs/2026-05-05-plugin-scicomp-redesign.md` and matching implementation plan added

### Validator State

* All 4 plugin.json manifests at v3.5.2; 25 agents (13 opus / 10 sonnet / 2 haiku);
  17 registered commands (2+10+3+2); 31 hub skills → 189 sub-skills (223 SKILL.md on disk);
  24 hook events (12 agent-core + 7 dev-suite + 5 science-suite).

## v3.3.2 (2026-04-13)

### Bug Fix
- **Hub routing tests**: Distinguish hub skills (with `../` sub-skill references) from standalone skills in `test_cross_suite_invariants.py` so non-hub skills like `thinkfirst` are not required to have Routing Decision Tree or Checklist sections

### Skill Registration
- **thinkfirst skill**: Register prompt-engineering skill in agent-core plugin manifest for user discoverability

### Maintenance
- **Version bump**: Coordinated 3.3.1→3.3.2 across all 3 suites

## v3.3.1 (2026-04-13)

### Skill Registration
- **thinkfirst skill**: Register prompt-engineering skill in agent-core plugin manifest for user discoverability

### Maintenance
- **Version bump**: Coordinated 3.3.0→3.3.1 across all 3 suites

## v3.3.0 (2026-04-12)

### CLI 2.1.104 Ecosystem Optimization
- **Agent maxTurns standardization**: Raise 10 agents to model tier targets (opus≥50, sonnet≥35)
- **Tool list enrichment**: EnterPlanMode/ExitPlanMode added to all 7 allowlist-based opus agents; CronCreate, ScheduleWakeup added to automation-engineer, devops-architect, sre-expert; Monitor added to smart-debug command
- **Hook expansion**: agent-core 12→17 events (+PreSubagentUse, ExecutionError, PermissionPrompt, ContextOverflow, CostThreshold), dev-suite 0→8 events (new hooks/ directory), science-suite 0→6 events (new hooks/ directory)
- **Forward-looking hooks**: ContextOverflow and CostThreshold handlers registered in agent-core for future CLI versions (will not fire on CLI 2.1.x)
- **Broken references fixed**: 5 phantom agent references in ultra-think and reflection commands resolved (research-intelligence, hpc-numerical-coordinator, ai-software-architect)
- **Settings harmonization**: dev-suite default maxTurns 35→40 to match other suites
- **Version bump**: Coordinated 3.2.0→3.3.0 across all 3 suites

### Agent & Skill Polish
- **Agent color scheme**: Added `color:` frontmatter field to all 24 agents for statusline differentiation (blue/cyan/green/magenta/red/yellow)
- **Abstract model tiers**: Replaced hardcoded model version strings with abstract tier names (opus/sonnet/haiku) across agent frontmatter
- **Hub skill triggers**: Improved skill description triggering patterns for better routing accuracy
- **CodeRabbit cleanup**: Removed uninstalled coderabbit agent from inventory and quality gate references

### Testing & CI
- **Cross-suite invariant tests**: 19 new tests in `test_cross_suite_invariants.py` covering 7 coverage gaps (color field presence, model tier validity, hook event naming, skill budget, version sync, agent-skill cross-refs, command registration)
- **CI quality gate**: New GitHub Actions workflow (`ci.yml`) running pytest, ruff, and mypy on PRs
- **Test count**: 135→154 total tests across the suite

**Validator State**

* metadata_validator 0/0/0; xref_validator all valid;
  context_budget_checker 206/206 (no skill over 80%);
  pytest 154/154; ruff + mypy clean; pip-audit clean.

## v3.2.0 (2026-04-12)

**Skill Validator Vacuous-Pass Fix**

* Fixed a vacuous-truth bug in `skill_validator.py` where the Overall
  Assessment reported "EXCELLENT" when no test corpus was provided.
  With `total_tests == 0`, all rate metrics returned `0.0%` via
  division guards, which satisfied the `< 10%` threshold — a classic
  vacuous pass. The validator now reports "NO DATA" when no corpus is
  configured, and gates action-required messages behind `total_tests > 0`.
* Added two regression tests to `test_skill_validator.py`:
  `test_no_corpus_reports_no_data` (end-to-end: load plugins without
  corpus, verify report contains "NO DATA" and not "EXCELLENT") and
  `test_zero_tests_metrics_accuracy` (unit: verify all
  `SkillValidationMetrics` properties return `0.0` when `total_tests == 0`).

**Validator State**

* metadata_validator 0/0/0; xref_validator 523/523 valid;
  context_budget_checker 206/206 (no skill over 80%);
  skill_validator NO DATA (no corpus — by design); pytest 120/120
  (+2 regression tests); ruff + mypy clean; pip-audit clean.

## v3.1.8 (2026-04-11)

**Dev-Tooling Polish**

* Replaced `interrogate` with `docstr-coverage` as the docstring coverage
  tool, dropping the archived `py` 1.11.0 transitive dependency and
  resolving PYSEC-2022-42969 (CVE-2022-42969, ReDoS) without needing
  the inline `--ignore-vuln` escape valve that v3.1.7 shipped with.
  Bare `pip-audit` now reports clean with zero ignored vulnerabilities.
* Added pip-audit CI gate via new `.github/workflows/audit.yml` workflow
  and `make audit` Makefile target. Both use bare `uv run pip-audit`
  with no inline ignores. The workflow triggers on push to main and on
  PRs that modify `pyproject.toml`, `uv.lock`, or the workflow itself.
* Surfaced `bayesian-sindy-workflow` in the `statistical-physicist` and
  `julia-pro` agent Related Skills tables — deferred from v3.1.7 because
  the skill itself was being extracted in the same release.

## v3.1.7 (2026-04-11)

**Bayesian SINDy Extraction**

* **New skill `bayesian-sindy-workflow`** extracted from the
  `equation-discovery` skill. The latter was at 88% of its context
  budget after a prior external Bayesian SINDy section pushed it
  over the 75% gate. Per CLAUDE.md, skills over 80% are at-risk and
  over 90% must be refactored — extraction resolves this.
* New skill lands at ~68.55% of budget with headroom for v3.1.8+
  growth. Structure:
  - When-to-prefer decision table: Bayesian vs classical SINDy
  - Three routes: horseshoe+NUTS, ensemble SINDy, UQ-SINDy (Julia)
  - Full 5-stage Lorenz-63 worked example:
    (1) `scipy.integrate.solve_ivp` + noise + central-difference,
    (2) 10-term second-order polynomial library,
    (3) NumPyro horseshoe prior + NUTS (4 chains, 1000 warmup, 2000 samples), funnel-reparam pointer,
    (4) ArviZ diagnostics (R-hat, ESS, PSIS-LOO),
    (5) Extract inclusion probabilities + credible intervals.
  - Prior-sensitivity analysis (HalfCauchy τ scale sweep,
    Piironen-Vehtari p0 parameterization pointer).
  - Julia sidebar using Turing + DataDrivenDiffEq with the
    Turing 0.37+ `truncated(...; lower=0)` keyword form (API drift
    caught via Context7 during verification).
* `equation-discovery` dropped from 3535 → 2984 tokens
  (88% → 74.6%, under the 75% Commit D gate). Removed the Bayesian
  SINDy H2 section (replaced with short pointer) and compressed
  "Related Python Packages" to a single table plus JAX-native caveat.
* Science-suite now has **117 sub-skills** (up from 116). The
  `bayesian-inference` hub grows from 9 → 10 sub-skills.

**Composition Headers**

* Added `## Composition with neighboring skills` section headers to
  three science-suite skills that had prose cross-references but
  lacked the canonical section header for discoverability:
  - `stochastic-dynamics` (5 bullets): SDE/ODE numerics via
    sciml-and-diffeq + jax-diffeq-pro; Bayesian UDE via
    bayesian-ude-workflow + bayesian-ude-jax; rare events via
    advanced-simulations; fluctuation theorems via
    non-equilibrium-theory; chemical jumps via catalyst-reactions.
  - `non-equilibrium-theory` (6 bullets): Langevin numerics,
    equilibrium theory, rare events, power-law tails, active matter,
    equation discovery.
  - `correlation-physical-systems` (5 bullets): analytical
    foundations, algorithms, experimental reduction, underlying
    dynamics, Julia↔Python freud handoff.

**freud IntermediateScattering Re-verification**

* Re-verified `freud.density.IntermediateScattering` against the
  current freud release via Context7 on 2026-04-11 — the analyzer is
  STILL NOT shipped in the density module. The `numpy.fft` +
  MDAnalysis fallback in `correlation-physical-systems` remains the
  recommended approach.
* Inline tag updated from `[unverified — see upstream freud docs for
  any newer release]` to `[re-verified absent 2026-04-11]`. Next
  re-verification scheduled for v3.1.8+.

**Tooling — pip-audit**

* Added `pip-audit 2.10+` to the dev dependency group for automated
  CVE scanning of Python dependencies. Wired into the v3.1.7
  per-commit validator gate as a new security dimension. Pass
  criterion: no HIGH or CRITICAL findings.
* **One HIGH finding ignored:** PYSEC-2022-42969 / CVE-2022-42969
  (ReDoS in `py.path.svnwc.InfoSvnCommand` regex). Reaches the repo
  via `interrogate 1.7.0 → py 1.11.0` transitive. The `py` library
  has been archived/unmaintained by pytest-dev since 2022 — no
  patched release exists. `interrogate` upstream tracks removal at
  `econchick/interrogate#142` but the fix is unreleased. In-repo
  exposure is **zero**: `interrogate` (a docstring-coverage tool)
  only imports `py` for file-path handling, never touching the
  vulnerable `svnwc` code path. Exception will be revisited in
  v3.1.8+ when `interrogate` can be replaced or removed.

**Validator State**

* metadata_validator: 0 errors / 0 warnings on all 3 plugins.
* xref_validator: 523/523 references valid (+4 from the new
  `bayesian-sindy-workflow` skill).
* context_budget_checker: 206/206 skills fit. `equation-discovery`
  74.6% (down from 88%, no longer in headroom warnings);
  `bayesian-sindy-workflow` 68.55% (new, under 70% Commit D gate);
  `non-equilibrium-theory` 78.98% (under 80%). No skill over 80%.
* skill_validator: EXCELLENT on science-suite + agent-core.
* pytest: 118/118 passing. ruff + mypy clean.
* pip-audit: no known vulnerabilities found, 1 ignored
  (PYSEC-2022-42969, rationale above).

## v3.1.6 (2026-04-11)

**Julia ↔ Python Parity Polish**

* **Julia → Python handoff for nonlinear time-series tools.** Added a new
  "Calling Python nonlinear-dynamics tools from Julia via PythonCall.jl"
  section in `chaos-attractors` covering nolds / antropy / IDTxl / pyEDM /
  pyunicorn / teaspoon (no native Julia equivalents). Canonical
  `PythonCall.jl` + `CondaPkg.jl` import pattern with a concrete `lyap_r`
  example and GIL-under-`@threads` caveats. Completes the Julia ↔ Python
  interop story with v3.1.5's reciprocal juliacall bifurcation path.
  Pointer edits in `nonlinear-dynamics` (hub ecosystem-selection table)
  and `time-series-analysis`.
* **BAR free-energy worked example** bridging Langevin ensemble and
  non-equilibrium theory. Added a 4-stage pipeline to
  `non-equilibrium-theory`: (1) JAX Langevin ensemble + `jax.lax.scan`
  to accumulate forward/reverse work samples, (2) BAR fit via
  `pymbar.other_estimators.bar` (Context7-verified — pymbar 4.0 moved
  it out of top level), (3) variance comparison vs Jarzynski cumulant
  expansion, (4) multi-state MBAR pointer with `alchemlyb` ecosystem
  wrapper for LAMMPS/GROMACS/NAMD/AMBER/OpenMM alchemical output.
  One-sentence cross-link added to `stochastic-dynamics` to preserve
  its 74% budget cap.
* **freud ecosystem for physical correlations.** Added a "Python freud
  ecosystem" section to `correlation-physical-systems` covering
  `freud.density.RDF`, `StaticStructureFactorDebye` /
  `StaticStructureFactorDirect` (with API-drift warning: Debye takes
  `num_k_values` not `bins`), Steinhardt `Q_l`, Hexatic, Nematic, and
  the `SolidLiquid` phase classifier. `freud.density.IntermediateScattering`
  tagged `[unverified]` (absent in freud 3.5.0) with a `numpy.fft` +
  MDAnalysis fallback. Algorithmic notes in
  `correlation-computational-methods` (AABBQuery neighbor-list reuse,
  `reset=False` multi-frame averaging, CuPy breakeven N≈10⁴, the
  "MDAnalysis/MDTraj as iterator, freud as analyzer" production pattern).
  One-line hub pointer in `correlation-analysis` with a
  `PythonCall.jl` handoff note for Julia users.

**Deferred**

* Item A (ML-FF CLI spot-check) — explicitly deferred until the user
  resumes active MLIP training.

**Validator State**

* metadata_validator: 0 errors / 0 warnings across all 3 plugins.
* xref_validator: 519/519 references valid.
* context_budget_checker: 205/205 skills fit. `non-equilibrium-theory`
  at 73.8% (under 75% Commit C gate, fallback #2 fired — Stage 3
  collapsed from for-loop to prose). `correlation-physical-systems`
  at 74.45% (under 75% Commit D gate, fallbacks #1+#2 fired — caveats
  compressed to 2 bullets, intermediate scattering as prose).
  `chaos-attractors` at 79% (under 80% at-risk line, compressed
  caveats).
* skill_validator: EXCELLENT on science-suite + agent-core.
* pytest: 118/118 passing.
* ruff: all checks pass. mypy: 0 errors (42 source files).

**Known forward items for v3.1.7+**

* `equation-discovery` at 88% budget (pre-existing from external
  commit, not a v3.1.6 regression) — flagged for v3.1.7 Bayesian
  SINDy extraction split.
* `freud.density.IntermediateScattering` presence in newer freud
  releases — re-verify when the correlation skills are next touched.

## v3.1.5 (2026-04-11)

**Julia/Python Parity Pass**

* **Fokker-Planck direct PDE methods** added to `stochastic-dynamics`:
  finite-difference / spectral discretization of the Fokker-Planck
  equation, boundary condition patterns, and cross-links to Langevin
  sampling.
* **Python bifurcation continuation escape hatch** added to
  `bifurcation-analysis` and `nonlinear-dynamics` — since
  `BifurcationKit.jl` is blocked on Julia 1.12, documented the
  `juliacall` path for calling Julia bifurcation routines from a
  Python-primary codebase, plus PyDSTool and AUTO-07p as
  Python-native alternatives.
* **Modern ML force fields** expansion in `ml-force-fields`:
  equivariant GNNs (NequIP, MACE, Allegro), Julia ACE stack
  (`ACEpotentials.jl`), training loops, active learning, energy-
  and-force loss balance. Budget-tight at 78%.
* **Julia Monte Carlo idioms** for `statistical-physics`: Metropolis
  sampler patterns with `@inbounds` / `@fastmath`, SIMD inner loops,
  parallel tempering via `Distributed.jl`, and tuning heuristics.

**Tooling & Dependencies**

* Added `types-PyYAML` dev dependency for mypy stubs.
* Tightened `self-improving-ai` triggers so they no longer overlap
  with `dspy-basics`.
* Added `tools/validation/command_file_linter.py` — a targeted
  structural linter for Claude Code command files with 5 rules
  (`fence-unbalanced` error, `heading-skip` warning,
  `step-ref-broken` error, `trailing-whitespace` info,
  `heading-duplicate` warning). Importable API + standalone CLI.
  Wired into `make validate`; non-blocking warnings. Caught a
  pre-existing duplicate `## Metrics` H2 in
  `dev-suite/commands/tech-debt.md`.
* Added 15 new linter tests; pytest suite grew from 60 → 103.

**Validator State**

* metadata_validator: 0/0/0 on all 3 plugins.
* xref_validator: 515/515 references valid (+3 from v3.1.4).
* context_budget_checker: 204/204 skills fit; 2 headroom warnings
  (`bifurcation-analysis` 79%, `ml-force-fields` 78%) — both under
  the 80% at-risk line.
* skill_validator: EXCELLENT on science-suite + agent-core.
* pytest: 103 passing (60 pre-existing + 12 non-English handling + 15 linter + 16 team-assemble).
* ruff clean. mypy: 0 errors with new `types-PyYAML` stub.

## v3.1.4 (2026-04-11)

**Research-Focus Optimization Pass (science-suite)**

* Aligned agents and skills with research in Bayesian MCMC
  (NUTS / Consensus MC / Pigeons), Universal Differential Equations,
  SINDy, nonlinear dynamics, time series, rare events / avalanche
  dynamics, non-equilibrium statistical physics, and point / jump
  processes.
* **9 new sub-skills** (none registered in `plugin.json` — discovered
  via hub references per the hub-skill architecture):
  `consensus-mcmc-pigeons` (non-reversible parallel tempering via
  Pigeons.jl, distinguished from Scott-2016 divide-and-conquer
  Consensus Monte Carlo), `bayesian-ude-workflow` (Turing + DiffEq +
  Lux staged pipeline), `bayesian-ude-jax` (Python/JAX counterpart
  via Diffrax + Equinox + NumPyro), `bayesian-pinn`
  (BNNODE/BayesianPINN split out of `neural-pde` to keep it under
  budget — neural-pde dropped from 78% → 65%), `point-processes`
  (Hawkes / HSGP / Julia PointProcesses.jl), `rare-events-sampling`
  (large-deviation / cloning / avalanche statistics),
  `self-improving-ai` (research overview for autonomous improvement),
  `dspy-basics` (DSPy programmatic prompts depth-skill), and
  `rlaif-training` (Constitutional AI / RLAIF / DPO depth-skill).
* **1 new agent-core skill**: `self-improving-agents` under the
  `reasoning-and-memory` hub — operational counterpart to
  science-suite's `self-improving-ai` (agents inside Claude Code vs
  research framework overview). Cross-linked with
  `prompt-engineering-patterns`.

**Research Audit Remediation**

* Closed 8 findings from the 2026-04-11 research audit:
  - Added `extreme-value-statistics` skill (GEV/GPD/Hill/Pickands/POT,
    return levels, non-stationary EVT) and wired it into
    `statistical-physics-hub`.
  - Wired the orphaned `robust-testing` sub-skill into the
    `research-and-domains` hub so it is reachable from hub routing.
  - Extended `rare-events-sampling` triggers to cover SOC, sandpile /
    Bak-Tang-Wiesenfeld, crackling noise, and avalanche-size
    distributions.
  - Resolved jump-diffusion routing: `stochastic-dynamics` now owns
    general physics jump-diffusion SDEs (Lévy flights, shot noise,
    regime-switching Langevin); `catalyst-reactions` stays scoped
    to biochemical reaction networks.
  - Added Bayesian SINDy coverage to `equation-discovery` (horseshoe-
    prior NumPyro, ensemble SINDy, UQ-SINDy via Turing) — flagged
    for v3.1.7 extraction when it pushed `equation-discovery` to 88%.
  - Disambiguated `sciml-modern-stack` vs `sciml-and-diffeq` by
    rewriting hub routing without touching the frozen
    `sciml-modern-stack` body.
  - Added missing trigger keywords (ADF, KPSS, Phillips-Perron, PELT,
    BinSeg, renewal processes, non-parametric Hawkes EM) to
    `time-series-analysis` and `point-processes`.

**Agent Updates**

* `julia-pro`: Bayesian stack upgraded to Turing + Pigeons; sensealg
  table rewritten with `GaussAdjoint` as the modern default and the
  ForwardDiff-bypasses-sensealg factual fix; decision tree adds UDE
  and multimodal branches.
* `julia-ml-hpc`: Related Skills table extended; Bayesian UDE
  delegation.
* `statistical-physicist`: Related Skills extended with
  `stochastic-dynamics`, `non-equilibrium-theory`, `point-processes`,
  `rare-events-sampling`, `correlation-math-foundations`,
  `correlation-physical-systems`.
* `ai-engineer`, `jax-pro`, `simulation-expert` also aligned.

**Codebase-Aware /team-assemble (agent-core)**

* Major rework of `/team-assemble`: static catalog → codebase-aware
  recommender / adapter / validator. **21 → 25 team templates.**
* **4 new teams**: `nonlinear-dynamics` (bifurcation, chaos, coupled
  oscillators, pattern formation — wires `nonlinear-dynamics-expert`
  to its documented delegation targets for the first time),
  `julia-ml` (Lux.jl/Flux.jl/MLJ.jl + CUDA.jl/MPI.jl distributed
  training), `multi-agent-systems` (orchestrator + reasoning-engine
  + context-specialist + ai-engineer for production multi-agent
  apps), `sci-desktop` (PyQt6/PySide6 + JAX scientific desktop apps
  with view/logic decoupling invariants).
* `ai-engineering` team swaps `reasoning-architect` for
  `context-architect` as the default 4th teammate (RAG/memory is
  the more common production need).
* Closed drift: **0 unused local agents** (down from 4 — orchestrator,
  context-specialist, julia-ml-hpc, nonlinear-dynamics-expert were
  previously unreferenced).
* New capabilities: Step 1.5 Codebase Detection (4-tier signal
  gathering with efficiency gates), Step 2.5 Signal → Team Mapping
  (25-row canonical fingerprint table), Step 2.6 Rank & Recommend
  (rule-based scoring with confidence labels), Step 2.6a Validation +
  2.6b Auto-fill, five new invocation modes (no-arg recommendation,
  `--no-detect` escape hatch).
* **Session cache**: Tier 0 cache at
  `/tmp/team-assemble-cache/<sanitized-abspath>.json` with mtime-based
  invalidation (15 min TTL); `--no-cache` bypass flag; never caches
  `project_type=unknown` results.
* **S1 prompt-injection safeguards** for README probes (HIGH
  severity): character neutralization, `<untrusted_readme_excerpt>`
  wrapping, 9 refusal-trigger patterns. Non-English README
  hardening via `language_hint` classification and auto-fill trust
  tiers (`latin`/`non-latin`/`mixed`/`empty` → `standard`/`low`/
  `very_low`). Non-Latin content is still wrapped and emitted, but
  surfaced under a dedicated review header.

**Tooling Hardening**

* Added `sys.path.insert` to 5 validators (`metadata_validator`,
  `xref_validator`, `skill_validator`, `doc_checker`,
  `plugin_review_script`) so CLI invocation via
  `python tools/validation/X.py` works without `PYTHONPATH=.`.
* `PluginLoader` consolidates YAML frontmatter parsing via new
  helpers (`_read_frontmatter`, `_normalize_component_entry`,
  `_normalize_component_list`); `skill_validator` and
  `xref_validator` consume normalized dicts.
* `xref_validator` gains disk-discovery of sub-skills so the
  hub-skill architecture validates cleanly: sub-skills not
  registered in `plugin.json` no longer false-positive as broken
  references. New regex extractors for relative and absolute skill
  links.
* Restored `requires = ["maturin>=1.0,<2.0"]` in rust-extensions
  scaffold — maturin is the actual PEP 517 build backend for PyO3
  projects; any future maturin 2.x must be an opt-in upgrade.
* `pyproject.toml`: excluded `test-corpus/` from mypy and ruff
  (scientific fixture files that are not installable).

**Key Refactors**

* Split `neural-pde` → `bayesian-pinn` to keep `neural-pde` under
  budget (65% of 200K tokens, down from 78%).
* `time-series-analysis` points to dedicated `point-processes` for
  event-time content.
* `stochastic-dynamics` gains JAX Langevin ensemble + SDE library
  selector + Fokker-Planck numerical path.
* `non-equilibrium-theory` gains BAR / Jarzynski / entropy
  production compute patterns + large-deviation theory with
  avalanche statistics.
* `catalyst-reactions` adds PDMP / jump-diffusion / `JumpProcesses.jl`
  beyond pure Gillespie.
* `equation-discovery` expands SINDy ecosystem (PySINDy + PyDMD +
  PySR).

**Validator State**

* metadata 0/0/0, xref 512/512 valid, context budget 204/204,
  pytest 60/60, ruff clean.

## v3.1.3 (2026-04-10)

**New Skill: thinkfirst (agent-core)**

* Added `thinkfirst` as a sub-skill under the `llm-engineering` hub.
  Interview-first workflow that clarifies vague user intent through
  a **Seven Dimensions framework** before any prompt is drafted —
  addresses the common failure mode where Claude generates polished
  prompts from ambiguous requirements.
* Positioned as the first branch in the `llm-engineering` routing
  tree so users with brain dumps hit clarification before reaching
  for production templates.
* Cross-linked with `prompt-engineering-patterns` to make the
  upstream/downstream relationship explicit: `thinkfirst` handles
  intent clarification, `prompt-engineering-patterns` handles
  production-grade refinement.

## v3.1.2 (2026-04-06)

**Bug Fixes**

* Removed duplicate `hooks` manifest entries from agent-core and dev-suite
  `plugin.json`. The `hooks/hooks.json` file is auto-discovered by convention;
  declaring it explicitly caused duplicate-load errors at startup.
* Fixed dev-suite `.lsp.json` structure to match expected schema.

**Documentation**

* Updated plugin READMEs to use hub→sub-skill notation matching CLAUDE.md
  (agent-core 13→15, dev-suite 49→58, science-suite 107→120 total skills).
* Rewrote `tools/README.md` to reflect current tooling (removed references to
  deleted `tools/generation/` directory and pre-v3.0 plugin names).

## v3.1.1 (2026-04-06)

**Bug Fixes**

* Set `strict: true` in marketplace.json to resolve conflicting manifests
  when both marketplace.json and individual plugin.json files declare components.
* Fixed agent teams guide reference in README (34 → 21 teams).

## v3.1.0 (2026-04-03)

**Hub-Skill Architecture**

* Introduced hub-skill routing: 26 hub skills route to 167 sub-skills via
  decision trees. Hubs are declared in plugin.json; sub-skills are discovered
  through hub routing. Eliminates ambiguous flat-list skill matching.
* agent-core: 3 hubs (agent-systems, reasoning-and-memory, llm-engineering) → 12 sub-skills.
* dev-suite: 9 hubs (backend-patterns, frontend-and-mobile, architecture-and-infra,
  testing-and-quality, ci-cd-pipelines, observability-and-sre, python-toolchain,
  data-and-security, dev-workflows) → 49 sub-skills.
* science-suite: 14 hubs (nonlinear-dynamics, jax-computing, julia-language,
  julia-ml-and-dl, sciml-and-diffeq, correlation-analysis, statistical-physics-hub,
  deep-learning-hub, ml-and-data-science, llm-and-ai, ml-deployment,
  simulation-and-hpc, research-and-domains, bayesian-inference) → 106 sub-skills.
* Each hub has: YAML frontmatter, Expert Agent reference, Core Skills with
  relative links, Routing Decision Tree, and Checklist.
* 14 registered commands (2 agent-core, 12 dev-suite, 0 science-suite).
  22 additional commands on disk are skill-invoked, not user-facing.
* Total: 24 agents, 14 registered commands, 26 hubs → 167 sub-skills (193 total).

**Knowledge Gap Closure (+28 skills, +3 commands)**

* Added 6 agent-core skills: prompt-engineering-patterns, memory-system-patterns,
  safety-guardrails, tool-use-patterns, agent-evaluation, knowledge-graph-patterns.
* Added 10 dev-suite skills: database-patterns, containerization-patterns,
  cloud-provider-patterns, message-queue-patterns, caching-patterns,
  graphql-patterns, accessibility-testing, websocket-patterns,
  search-patterns, mobile-testing-patterns.
* Added 12 science-suite skills: computer-vision, nlp-fundamentals,
  bioinformatics, time-series-analysis, control-theory, experiment-tracking,
  signal-processing, symbolic-math, reinforcement-learning, quantum-computing,
  federated-learning, advanced-optimization.
* Added 3 science-suite commands: run-experiment, analyze-data, paper-review.
* Deduplicated prompt-engineering-patterns (removed science-suite copy,
  migrated resources to agent-core).

**Agent Optimization (24 agents)**

* Added `background: true` to 18 agents for parallel dispatch.
* Upgraded neural-network-master and simulation-expert to opus model tier.
* 9 opus agents: orchestrator, reasoning-engine, software-architect, debugger-pro,
  research-expert, statistical-physicist, nonlinear-dynamics-expert,
  neural-network-master, simulation-expert.
* Right-sized maxTurns on 4 agents.
* Added "Use when..." activation triggers to all 24 agent descriptions.
* Fixed cross-suite delegation annotations (added `(dev-suite)` / `(science-suite)`).
* Fixed invalid `security-auditor` → `quality-specialist` in context-specialist.
* Fixed duplicate `ml-expert` row → `devops-architect (dev-suite)` in simulation-expert.

**Skill Quality & Integrity**

* All 193 skills have: trigger phrases, Expert Agent sections, and checklists.
* Fixed 235 broken relative links (`./` → `../`, `.../` → `../`) across 38 files.
* Zero orphaned skills — all 193 reachable via hub routing.
* Resolved routing overlaps: ml-and-data-science/ml-deployment/deep-learning-hub
  triangle disambiguated; error-handling-patterns scoped to Python;
  iterative-error-resolution scoped to CI/CD.
* Reduced sciml-modern-stack from 84% → 79% budget (NeuralPDE.jl dedup).
* Refactored testing-patterns from 96% to under 75% context budget.
* 193/193 skills within 2% context budget.

**Security Fixes**

* Gated `commit_fixes()` behind `--auto-commit` flag in iterative-error-resolution
  engine (default: dry-run showing diff).
* Added package name validation regex for npm/pip subprocess calls.
* Replaced `git add .` with `git add --update` for safe staging.
* Added CLI argument validation for `gh` subprocess calls.
* Anchored SessionStart hook matcher to `^(startup|resume)$`.

**Team Consolidation (35 → 21 teams)**

* Consolidated `/team-assemble` from 35 to 21 templates (40% reduction).
* Merged 5 overlapping pairs: pr-review + full-pr-review, quality-audit +
  security-harden + code-health, sci-pipeline + dl-research, md-campaign +
  ml-forcefield, docs-sprint + reproducible-research.
* Removed 7 niche/broken teams: duplicate feature-dev, hf-ml-publish (broken ref),
  hpc-interop, monorepo-refactor, codebase-archaeology, agent-sdk-build,
  stat-phys, debug-full-audit.
* Added alias resolution table for backward compatibility with old team names.
* Fixed duplicate agent types per team, sharpened role names, added debug
  cross-references, improved placeholder specificity.

**Documentation**

* Rewrote all reference docs for hub architecture: agents.md, commands.md,
  cheatsheet.md, 3 suite RST files, README.md, CLAUDE.md, index.rst, changelog.
* Rewrote agent-teams-guide.md for 21-team catalog with updated quick reference
  and detailed sections.
* Docs build with zero warnings. 60/60 tests pass.

**Governance**

* Added skill size governance policy to CLAUDE.md (>3000 bytes = review required).
* 14 commands intentionally registered; 22 skill-invoked commands on disk by design.

## v3.0.0 (2026-04-02)

**Julia ML/DL/HPC Expansion**

* Added `julia-ml-hpc` agent (sonnet) for Julia ML, Deep Learning, and HPC.
  Covers Lux.jl/Flux.jl, MLJ.jl, CUDA.jl, KernelAbstractions.jl, MPI.jl,
  GraphNeuralNetworks.jl, and ReinforcementLearning.jl.
* Added 10 new Julia skills: `julia-neural-networks`, `julia-neural-architectures`,
  `julia-training-diagnostics`, `julia-ad-backends`, `julia-ml-pipelines`,
  `julia-gpu-kernels`, `julia-hpc-distributed`, `julia-model-deployment`,
  `julia-graph-neural-networks`, `julia-reinforcement-learning`.
* Updated 4 existing agents (julia-pro, neural-network-master, ml-expert,
  simulation-expert) with julia-ml-hpc delegation rows.
* Added Julia cross-references to 7 existing Python/JAX skills.

**Nonlinear Dynamics Expansion (2026-03-31)**

* Added `nonlinear-dynamics-expert` agent (opus) for bifurcation theory,
  chaos analysis, network dynamics, and pattern formation.
* Added 8 nonlinear dynamics skills: bifurcation-analysis, chaos-attractors,
  pattern-formation, equation-discovery, network-coupled-dynamics, and more.

**Agent-Skill Synergy (100% Coverage)**

* Added Expert Agent pointers to all 142 skills (was 47% → now 100%).
* Agent-core: 7/7 skills now reference their owning agent with cross-references.
* Dev-suite: 39/39 skills now mapped to 9 domain agents.
* Science-suite: 29 orphan skills assigned to correct agents.

**Architecture Reorganization (5 suites -> 3 suites)**

* Merged engineering-suite + infrastructure-suite + quality-suite into a single **dev-suite**.
* Eliminates 27 cross-suite agent delegation edges — all now intra-suite.
* New structure: agent-core (3 meta-agents), dev-suite (9 agents, 27 commands, 39 skills), science-suite (12 agents, 96 skills).
* Total: 24 agents, 33 commands, 142 skills across 3 suites.

**Skill Consolidation (131 -> 124 skills)**

* Merged 7 overlapping skill pairs with zero function loss:
  - advanced-reasoning + structured-reasoning -> reasoning-frameworks
  - meta-cognitive-reflection + comprehensive-reflection-framework -> reflection-framework
  - ai-assisted-debugging + debugging-strategies -> debugging-toolkit
  - comprehensive-validation-framework merged into comprehensive-validation
  - machine-learning-essentials absorbed into machine-learning
  - parallel-computing-strategy absorbed into parallel-computing
  - python-testing-patterns + javascript-testing-patterns -> testing-patterns

**v2.1.88 Spec Compliance**

* Migrated all manifests to `.claude-plugin/plugin.json` per official plugin spec.
* Removed non-spec `version`/`color` fields from all agent and command frontmatter.
* Version now lives only in `plugin.json` (single source of truth).
* Added explicit `name` field to 27 commands that were missing it.
* Updated metadata validator schema from v2.1.42 to v2.1.88.

**Agent Hardening**

* Added `effort` field (low/medium/high) to all 24 agents.
* Extended `memory: project` to all 24 agents (was 11).
* Added explicit `tools` or `disallowedTools` to all 24 agents (was 1).
* Added `background: true` to 5 research-focused agents.
* Added `isolation: worktree` to app-developer and automation-engineer.

**Model Tier Optimization**

* Assigned Opus to 6 deep-reasoning agents: orchestrator, reasoning-engine, software-architect, debugger-pro, research-expert, statistical-physicist.
* Assigned Haiku to documentation-expert for speed-optimized doc generation.
* Fixed neural-network-master from `inherit` to explicit `sonnet`.

**Hook Expansion (3 -> 10 events)**

* agent-core: Added PostToolUse, PostCompact, SubagentStop, PermissionDenied, TaskCompleted (3 -> 8 events).
* dev-suite: Added PostToolUse (auto-lint for Python/JS/TS) and SubagentStop (2 events).

**New Infrastructure**

* Added `output-styles/` directory to agent-core and dev-suite (terse + verbose modes).
* Added `settings.json` with default agent configuration to all 3 suites.
* Added `.lsp.json` to dev-suite (Pyright + TypeScript language servers).
* Updated marketplace.json for 3-suite architecture.

**Cleanup**

* Removed obsolete `_optimization/` directory (v2.1.42 audit patches all superseded).
* Stripped `version` field from all 121 skill SKILL.md frontmatter files.
* Removed stale suite references from all command body content (13 files).
* Updated all documentation: README, CLAUDE.md, Sphinx docs, cheatsheet, changelog, agent-teams-guide.

## v2.2.1 (2026-02-15)

**Debugging Team Templates**

* Added 5 debugging agent teams (teams 34-38): `debug-gui`, `debug-numerical`, `debug-schema`, `debug-triage`, and `debug-full-audit`.
* Teams use a proven Core Trio pattern (explorer → debugger → python-pro) plus rotating domain specialists.
* Updated team-assemble catalog from 33 to 38 teams.
* Updated all docs to reflect new team count: README, cheatsheet, commands, agent-core RST and README.

**Version Consistency**

* Bumped all 208 versioned files from 2.2.0 to 2.2.1.
* Synchronized marketplace.json, plugin.json, agents, commands, skills, and docs.
* Added `.serena/` to `.gitignore`.
* Added `team-assemble` command to marketplace agent-core entry.

## v2.2.0 (2026-02-14)

**Agent Teams & Core**

* **New Feature**: Added Agent Teams support with `team-assemble` command and guide.
* Added project-level configuration support (`.serena/project.yml`).
* Implemented new hooks system (`pre_task`, `session_start`).

**Suite Updates**

* **Science Suite**: Updated agents and skills to v2.2.0; enhanced metadata validation.
* **Quality Suite**: Comprehensive skill updates and new validation tools.
* **Engineering & Infrastructure**: Full suite updates with new skills and agents.

**Marketplace & Configuration**

* Bumped all marketplace.json versions from 2.1.0 to 2.2.0.
* Added `team-assemble` command to agent-core marketplace entry.
* Added `.serena/` to `.gitignore`.

**Maintenance**

* Updated dependencies and lockfile.
* Added context budget checker tool.

## v2.1.0 (2026-01-20)

**Suite Consolidation**

* Consolidated 31 legacy plugins into 5 powerful suites:

  - **agent-core**: Multi-agent coordination, reasoning, and LLM applications
  - **engineering-suite**: Full-stack development and platform-specific implementations
  - **infrastructure-suite**: CI/CD automation, observability, and Git workflows
  - **quality-suite**: Code quality, testing, debugging, and documentation
  - **science-suite**: Scientific computing, HPC, JAX/Julia, and data science

**Flattened Skills Architecture**

* Restructured all skills to a **flat directory structure** for reliable auto-discovery.
* Previously nested skills (e.g., `jax-mastery/jax-bayesian-pro`) are now peers
  at the same directory level (e.g., `skills/jax-bayesian-pro/`).
* Meta-skills (`jax-mastery`, `julia-mastery`) remain as aggregators linking
  to related skills.
* Science suite now contains 80 flattened skills for comprehensive coverage.

**Agent Improvements**

* Standardized agent metadata with consistent colors, versions, and examples.
* Enhanced agent system prompts with explicit activation rules.
* Aligned all agents and skills to version 2.1.0.

**Command Updates**

* Renamed `feature-dev` to `eng-feature-dev` to prevent conflicts with
  the core `feature-dev` plugin.
* Added version metadata to all commands.

**Documentation**

* Updated documentation system for the new 5-suite architecture.
* Auto-generated suite RST files from plugin.json manifests.

## v2.0.0 (2025-12-15)

* Initial release of the consolidated architecture.
