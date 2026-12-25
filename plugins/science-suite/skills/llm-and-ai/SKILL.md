---
name: llm-and-ai
description: "Use when building with large language models for science: retrieval-augmented pipelines over papers, LangChain, LLM-driven discovery, evaluating model outputs, NLP on research text, or wiring an LLM into experiments and numerical code. For training your own network use deep-learning."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# LLM and AI

Orchestrator for LLM application development and AI engineering. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`sci-workflow-engineer`**: Specialist for LLM integration into scientific pipelines, RAG systems, and AI product development.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/sci-workflow-engineer.md`
  - *Capabilities*: LLM APIs, LangChain, RAG pipelines, prompt engineering, evaluation frameworks, and NLP.

## Core Skills

### [LLM Application Dev](../llm-application-dev/SKILL.md)
Building LLM-powered apps: API integration, streaming, tool use, and agent patterns.

### [LLM Evaluation](../llm-evaluation/SKILL.md)
Evaluation frameworks: benchmarks, LLM-as-judge, human evaluation, and output quality metrics.

### [LangChain Architecture](../langchain-architecture/SKILL.md)
LangChain / LangGraph: chains, agents, memory, tools, and multi-step workflows.

### [RAG Implementation](../rag-implementation/SKILL.md)
Retrieval-Augmented Generation: vector stores, chunking, re-ranking, and hybrid retrieval.

### [NLP Fundamentals](../nlp-fundamentals/SKILL.md)
NLP foundations: tokenization, embeddings, text classification, NER, and sequence modeling.

## Routing Decision Tree

```
What is the LLM / AI task?
|
+-- Build an LLM-powered application (not RAG or LangChain)?
|   --> science-suite:llm-application-dev
|
+-- Evaluate LLM output quality?
|   --> science-suite:llm-evaluation
|
+-- Use LangChain / LangGraph agents?
|   --> science-suite:langchain-architecture
|
+-- Build a RAG system?
|   --> science-suite:rag-implementation
|
+-- NLP text processing / embeddings?
|   --> science-suite:nlp-fundamentals
|
+-- LLM-driven scientific pipeline / codegen prompt / experiment template / research workflow automation?
|   --> [delegate to sci-workflow-engineer agent] — no sub-skill covers this; route directly to the agent
|
+-- None of the above / concern is ambiguous?
    --> Delegate to sci-workflow-engineer for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| API integration, streaming, tool use | `science-suite:llm-application-dev` |
| Benchmarks, LLM-as-judge | `science-suite:llm-evaluation` |
| Chains, agents, memory | `science-suite:langchain-architecture` |
| Vector stores, re-ranking | `science-suite:rag-implementation` |
| Tokenization, embeddings, NER | `science-suite:nlp-fundamentals` |

## Checklist

- [ ] Use routing tree to select the most specific sub-skill
- [ ] Define evaluation metrics before building the application
- [ ] Prototype prompts with `llm-application-dev` before full implementation
- [ ] Benchmark RAG retrieval recall before optimizing generation
- [ ] Validate LLM outputs against ground truth with `llm-evaluation`
- [ ] Use structured outputs (JSON mode / function calling) to reduce parsing failures
- [ ] Monitor token costs and latency in production LLM applications
- [ ] Store prompt versions alongside model versions for reproducibility
