Scientific Workflows
====================

Patterns for using the **science-suite** agents and :term:`hub skills <Hub Skill>` in research computing pipelines.

.. note::

   Since v3.1.0, skills use a two-tier :term:`Hub Skill` architecture. The hub
   skills listed below route to specialized sub-skills via their
   :term:`Routing Decision Tree`. You invoke the hub; it dispatches to the
   right sub-skill automatically.

Bayesian Inference Pipeline
---------------------------

A typical Bayesian parameter estimation workflow combines ``@jax-pro`` for
model implementation with ``@research-expert`` (research-suite) for methodology.

1. Define the forward model with JAX (hub: ``jax-computing`` → sub: ``jax-core-programming``).
2. Build the probabilistic model in NumPyro (hub: ``bayesian-inference`` → sub: ``numpyro-core-mastery``).
3. Run NUTS sampling and diagnose convergence (hub: ``bayesian-inference`` → sub: ``mcmc-diagnostics``).
4. Visualize posteriors with ArviZ (hub: ``ml-and-data-science`` → sub: ``scientific-visualization``).

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)  # before any array is created

   import numpyro
   from numpyro.infer import MCMC, NUTS

   # 1. Forward model (JIT-compiled)
   @jax.jit
   def model_predict(params, x):
       return params["a"] * jax.numpy.exp(-params["k"] * x)

   # 2. NumPyro model
   def bayesian_model(x, y_obs=None):
       a = numpyro.sample("a", numpyro.distributions.LogNormal(0, 1))
       k = numpyro.sample("k", numpyro.distributions.HalfNormal(1))
       sigma = numpyro.sample("sigma", numpyro.distributions.HalfNormal(0.1))
       y_pred = model_predict({"a": a, "k": k}, x)
       numpyro.sample("obs", numpyro.distributions.Normal(y_pred, sigma), obs=y_obs)

   # 3. Run MCMC on your measured arrays x_data, y_data
   kernel = NUTS(bayesian_model)
   mcmc = MCMC(kernel, num_warmup=500, num_samples=2000, num_chains=4)
   mcmc.run(jax.random.PRNGKey(42), x_data, y_obs=y_data)

Molecular Dynamics Campaign
---------------------------

For MD simulation campaigns, combine ``@simulation-expert`` with ``@jax-pro``
for differentiable physics.

1. Set up force fields and initial configurations (hub: ``advanced-simulations`` → sub: ``md-simulation-setup``).
2. Run production simulations (``md-sim`` for one GROMACS or OpenMM run from a structure file, or JAX-MD for simple systems such as Lennard-Jones; hub ``advanced-simulations`` for LAMMPS, polymer networks, driven protocols and campaign design).
3. Analyze trajectories: RDF, MSD, viscosity (hub: ``advanced-simulations`` → sub: ``trajectory-analysis``).
4. Compute correlation functions: F(q,t) and stress autocorrelation from the trajectory (hub: ``advanced-simulations`` → sub: ``trajectory-analysis``); to implement a correlator itself (hub: ``science-hub`` → sub: ``correlation-analysis`` → ``correlation-computational-methods``).

Research Paper Implementation
-----------------------------

Reproducing results from published papers requires systematic methodology. In v3.4.0 the research-methodology skills moved from ``science-suite`` to the new ``research-suite``.

1. Extract architecture and equations (``research-suite`` skill: ``research-paper-implementation``).
2. Implement in JAX or Julia (science-suite hubs: ``jax-computing``, ``julia-language``).
3. Validate against reported benchmarks (``research-suite`` skill: ``research-quality-assessment``).
4. Create publication-quality figures (science-suite hub: ``ml-and-data-science`` → sub: ``scientific-visualization``).

Analyzing Research Data
-----------------------

Describe the data and the question, or type ``/statistical-analysis`` (science-suite).

1. Name the independent unit first: several readings of one specimen count as one specimen.
2. The skill chooses the comparison from the design and runs ``stats_jax.py compare`` (JAX, float64) for the effect, its interval and p.
3. For sample size before an experiment, it runs ``stats_jax.py power`` for separate groups, or the function ``paired_power`` of that script for a paired design.
4. For a mixed or hierarchical model, or to work in Julia, it starts from the recipes in its ``references/`` folder.

``/analyze-data`` uses the same skill and adds the figure; it runs only when typed.

Peer Review of a Manuscript
---------------------------

Producing a rigorous, journal-ready peer review is a distinct workflow from reproducing papers or assessing quality internally.

1. Trigger ``scientific-review`` skill in ``research-suite`` with the paper (PDF/DOCX/text) and optionally the target journal name.
2. The skill performs six-lens analysis (domain, methodology, critical thinking, results and data presentation, writing quality, ethical integrity) and produces a ``.docx`` referee report with Confidential Comments to Editor.
3. For internal scoring without the ``.docx`` deliverable, use ``research-quality-assessment`` instead.

Research-Spark: Idea to Fundable Plan
--------------------------------------

Refining a rough research idea into a scoped, testable, fundable program. Users start with the single ``research-spark`` hub skill; it reads the request, jumps to the stage it needs (for example "has this been done" to the literature check, "poke holes in my plan" to the review), and loads the stage skills below by path. Nine artifact-gated stages in ``research-suite``:
1. Stage 1 — ``spark-articulator``: decompose raw notes into epistemically tagged knowledge primitives.
2. Stage 2 — ``spark-articulator``: relationship map across the fragments.
3. Stage 3 — ``spark-articulator``: 5-10 candidate idea cards.
4. Stage 4 — ``landscape-scanner``: two-pass literature (orientation, adversarial novelty search).
5. Stage 5 — ``landscape-scanner``: weighted ranking with hard rejections; primary idea plus backups.
6. Stage 6 — ``falsifiable-claim``: seven-component argument with a central insight.
7. Stage 7 — ``falsifiable-claim``: three-aim research architecture.
8. Stage 8 — ``experiment-designer``: claim-to-evidence matrix and minimum viable evidence.
9. Stage 9 — ``premortem-critique``: eight-perspective adversarial review with loop-back.
Optional tracks, entered on request: ``theory-scaffold`` (stepwise derivation to a LaTeX formalism; delegates to ``nonlinear-dynamics-expert`` or ``statistical-physicist`` in science-suite when applicable) and ``numerical-prototype`` (JAX or Julia solver with three validation passes; delegates to ``jax-pro`` / ``julia-pro`` / ``simulation-expert``). The prototype needs the theory track's ``T2_formalism.tex``.
A ``proposal_draft.md`` concept note is assembled only after ``workspace_check.py`` exits 0.
The ``research-spark-orchestrator`` agent drives the pipeline, owns ``_state.yaml``, and asks the main session to dispatch fresh reviewers at Stage 4 Pass B, Stage 5 and Stage 9.

Full Research Proposal
----------------------

``/research-proposal`` (research-suite) writes or checks a PhD proposal, grant narrative or facility proposal in English or Chinese.

1. ``proposal.py`` fetches each reference from its DOI record and refuses invented, mismatched and retracted ones.
2. For physics topics, science-suite agents review the aims and then the methods; ``--science off|advice|checks|pilot`` sets the depth.
3. ``brief.md`` must say ``Drafting: full`` or ``Drafting: assist``; ``check`` and ``render`` stop without it. Use ``assist`` when the funder refuses AI-written text: the skill then prepares the outline, references and review, not the text.
4. For a rough idea that has no plan yet, start with ``research-spark``. Its results are reused after a check for unfinished or outdated stages.

Related
-------

- :doc:`/suites/research-suite` — Full research-suite reference (2 agents, 4 workflow tracks)
- :doc:`/suites/science-suite` — Full science-suite reference (19 hubs → 144 sub-skills)
- :doc:`/glossary` — Hub Skill, Sub-Skill, and Routing Decision Tree definitions
