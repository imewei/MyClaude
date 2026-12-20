---
name: evidence-synthesis
disable-model-invocation: true
description: Conduct systematic literature reviews (PRISMA), meta-analyses, and evidence grading (GRADE). This skill should be used when the user asks to "systematic review", "meta-analysis", "PRISMA flow diagram", "grade this evidence", "pool effect sizes", "compute I-squared / Q-statistic", "GRADE summary table", "publication-bias funnel plot", "weigh evidence across studies with different protocols", or any request to aggregate findings across multiple studies (including small-n soft-matter or materials studies) or evaluate evidence quality at the field level. For a structured three-layer literature scan inside an active research-spark project, use `landscape-scanner`; for peer-reviewing a single manuscript, use `scientific-review`.
---

# Evidence Synthesis

> **SEE ALSO:** For general multi-source research synthesis outside the research-spark pipeline's artifact contract, use `ruflo-goals:deep-researcher` or `ruflo-goals:research-synthesize`.
> Use this skill for systematic reviews (PRISMA), meta-analyses, and formal evidence grading (GRADE).

Systematic methods for aggregating and evaluating scientific evidence.

## Expert Agent

For complex reviews and meta-analyses, delegate to:

- **`research-expert`**: Unified specialist for Evidence Synthesis.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-expert.md`
  - *Capabilities*: PRISMA workflows, bias assessment, and GRADE evaluation.

## Systematic Reviews (PRISMA)

### Workflow
1.  **Protocol Registration**: Define inclusion/exclusion criteria. PROSPERO takes only reviews with a health-related outcome; for materials topics date and publish the protocol (for example on OSF).
2.  **Search Strategy**: Boolean logic across databases (PubMed, IEEE Xplore, arXiv; Web of Science or Scopus for materials and soft matter).
3.  **Screening**: Title/Abstract screening followed by Full-text review.
4.  **Extraction**: Standardized data extraction forms.
5.  **Synthesis**: Qualitative or quantitative (meta-analysis) synthesis.

### PRISMA Checklist
- [ ] Rationale and objectives defined.
- [ ] Eligibility criteria specified.
- [ ] Information sources listed.
- [ ] Search strategy documented (reproducible).
- [ ] Selection process described.
- [ ] Data collection process defined.

## Meta-Analysis

### Effect Size Calculation
- **Continuous**: Cohen's d, Hedges' g.
- **Binary**: Odds Ratio (OR), Relative Risk (RR); pool log OR / log RR.

### Heterogeneity
With per-study effect $y_i$, variance $v_i$, weights $w_i = 1/v_i$, pooled $\hat\theta = \sum w_i y_i / \sum w_i$ (SE $=1/\sqrt{\sum w_i}$):
- **Q-statistic**: $Q = \sum w_i (y_i - \hat\theta)^2$, compared with $\chi^2_{k-1}$. Low power with few studies.
- **I² statistic**: $I^2 = (Q-(k-1))/Q$ if $Q > k-1$, else $0$ (needs $k \ge 2$; omit for a single study), the share of variation beyond chance. Rough guide only (about 25%, 50%, 75% = low, moderate, high); read it with its confidence interval, the number of studies, and the size and direction of the effects, not as a fixed cutoff.

### Fixed vs Random Effects
- **Fixed Effects**: Assumes one true effect size (weights above).
- **Random Effects**: Assumes distribution of effect sizes (generally preferred); weights $w_i^* = 1/(v_i+\tau^2)$, with DerSimonian-Laird $\tau^2 = \max(0, (Q-(k-1))/(\sum w_i - \sum w_i^2/\sum w_i))$.

### Publication Bias
Funnel plot: effect (x) against standard error (y, axis inverted). Asymmetry suggests small-study effects or publication bias; test with Egger regression only when $k \ge 10$; for log odds ratios (effect and standard error are correlated) prefer a modified test (Harbord, Peters).

## Evidence Grading (GRADE)

| Level | Definition |
|-------|------------|
| **High** | Very confident that the true effect lies close to the estimate. |
| **Moderate** | Moderately confident in the effect estimate. |
| **Low** | Confidence is limited; true effect may be substantially different. |
| **Very Low** | Very little confidence in the effect estimate. |

### Downgrading Factors
1.  **Risk of Bias**: Poor study design/execution.
2.  **Inconsistency**: Unexplained heterogeneity ($I^2$).
3.  **Indirectness**: Population/intervention differs from PICO.
4.  **Imprecision**: Wide confidence intervals.
5.  **Publication Bias**: Missing negative studies.

## Soft-matter and materials evidence

When the studies differ in chemistry, protocol, specimen preparation and read-out, with few specimens each, read `references/soft-matter-examples.md`: when to synthesise without pooling, an extraction table with the controls that matter, a checklist in place of a score, how to compare studies that disagree, and small-n handling.

## Related skills

- `landscape-scanner` (research-spark Stages 4 and 5) — when the goal is a gap-finding literature scan inside an active research-spark project rather than a formal PRISMA review. Uses three-layer scan (foundational / recent / adjacent) + Reviewer 2 pass, not PRISMA flow diagrams.
- `research-quality-assessment` — when evaluating a *single* manuscript's rigor rather than aggregating across many.
- `scientific-review` — when producing a .docx peer-review deliverable for a specific journal submission.
