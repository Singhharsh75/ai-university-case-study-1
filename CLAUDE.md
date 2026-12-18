# Case-Study1: Enterprise Knowledge-Retrieval Assistant

Case study 1 of 4 (upGrad Enterprise / PwC Emerging Business, AI Engineer track). Brief: a retrieval-augmented
assistant for a global tech company's support desk. It must answer from documented knowledge
with a citation for every claim, and say "I don't know" rather than guess.

Chosen use case: **customer-facing self-serve knowledge assistant** that escalates to a human
below a confidence threshold. Full design: [docs/design.md](docs/design.md).

## Current state
- **Built:** hybrid retrieval v1; **GraphRAG v2** (`src/graph_rag/`, multi-hop over KB-/TKT-/PN- references, prompt enrichment, rollback and fallback); three-tab Streamlit UI (Hybrid RAG, GraphRAG, Developer behind a passcode); Sonnet-primary / Haiku-fallback LLM layer; security controls and an OWASP **red-team agent** (`src/redteam/`, last offline run: 0 vulnerable, 30 defended); observability panel and a v1-vs-v2 **comparison table**; two knowledge bases (support vault, and the interlinked Nimbus Edge graph demo KB in `docs/knowledge_base/`).
- **Testing status:** tests for the graph KB and the knowledge-base UI were written but NOT yet run (testing was deferred by request). Run `python3 -m pytest -q tests` first and fix what breaks. Retrieval changes since the last green run: model names are no longer code edges, hops start from a wider pool (`hop_seeds=8`, `max_code_df=25`), tickets in the vault are unaffected (no KB-/TKT-/PN- ids), but confirm the v2 vault baseline.
- **Golden status (vault, v1):** recall@k 0.875, precision@k 0.25, MRR 0.78, abstain 1.0, stale leaks 0. g04 is a flagged known failure for both pipelines.
- **Graph demo KB probe:** hybrid found 0/6 designed graph questions, GraphRAG 6/6, controls 4/4 in both (tuned on these same questions; needs held-out questions).
- **Built, untested:** semantic response cache (`cache.py`, entity/context/config guards, optional LLM verify), streaming first-token latency and tokens/s (opt-in), word error rate with golden `reference_answer`s, retrieval-throughput benchmark, embedder A/B tool (`ab_embedder.py`, not run). Cache and streaming are wired into the Developer tab.
- **Not built:** query triage / model router, 100-item golden set, tuned graph weights, adopting MiniLM for retrieval (decide from `docs/embedder_ab.md` after running the A/B).
- **Blocked:** the OpenRouter org guardrail returns 404 for Gemini/Gemma/Nemotron; do not try to bypass it.

## Layout
- `src/hybrid_rag/` — retrieval package
  - `corpus.py` — `Document`, source-aware chunking (manual / wiki / ticket), version parsing
  - `index.py` — BM25 index, dense index, `HashingEmbedder` (offline default), `SentenceTransformerEmbedder` (optional)
  - `retriever.py` — `HybridRetriever`, `RetrieverConfig` (all tunable hyperparameters), RRF fusion, abstain gate, `with_config()`
  - `answer.py` — extractive cited answer and escalation message (no LLM)
  - `data.py` — loads the vault (`parse_vault_file`) and `data/golden_set.json`
  - `evaluate.py` — golden-set metrics and baseline comparison
- `data/knowledge_vault/` — GENERATED synthetic vault (`manuals/`, `wiki/`, `tickets/`, front matter incl. `access`). Do not hand-edit; change `scripts/generate_vault.py` and re-run it.
- `scripts/generate_vault.py` — seeded generator for the vault
- `src/hybrid_rag/profile.py` — corpus profile
- `src/hybrid_rag/metrics.py` — live answer-quality proxies (groundedness, citation accuracy, faithfulness) and session summary
- `data/` — 10-item golden set, `golden_baseline.json`
- `app/streamlit_app.py` — Streamlit frontend: customer chat tab and developer tab
- `tests/` — unit tests (`test_hybrid_rag.py`, `test_answer_and_config.py`), golden regression (`test_golden_regression.py`), headless UI (`test_app.py`)
- `docs/design.md` — design doc: architecture choice, versions, parameters, evaluation plan
- `second-brain/` — Obsidian vault for notes (see below)
- `.env` / `.env.example` — environment variables. `.env` is git-ignored; never commit or print its values.

## Commands
```bash
pip install -r requirements.txt
python3 -m pytest -q tests
streamlit run app/streamlit_app.py
python3 scripts/generate_vault.py                                # regenerate the vault (deterministic)
PYTHONPATH=src python3 -m hybrid_rag.profile                     # corpus profile
PYTHONPATH=src python3 -m hybrid_rag.evaluate                    # golden-set metrics + regression check
PYTHONPATH=src python3 -m hybrid_rag.evaluate --write-baseline   # only after an intentional retrieval change
```
Any retrieval change must keep `tests/test_golden_regression.py` green. If a metric legitimately changes,
rewrite the baseline in the same commit so the diff is reviewable. Never edit golden items to make them pass.

## Architecture rules (v1 = hybrid, branch `main`)
- Retrieval is the versioned unit. v1 (hybrid) and v2 (GraphRAG) live in the same codebase (`hybrid_rag/` and `graph_rag/`); v2 never edits v1 results except by the capped, explained graph steps, and it abstains exactly when v1 does.
- Hybrid is chosen because exact codes and SKUs need lexical matching, and paraphrased questions need dense matching.
  Do not replace it with pure dense: that fails exact error codes.
- Chunking follows each source type. Do not apply one fixed character count to all three.
- Only the newest `version` of each `doc_family` is searchable. Version lives in metadata from creation. Don't build a separate pipeline for versions.
- Abstain when the dense score is weak **and** BM25 has no lexical match. Both signals must be weak.
- Thresholds (`min_dense_score`, `top_k`, etc.) are placeholders until tuned on the golden set. Do not describe them as final.
- The BM25 `min_bm25_score` is "any lexical match" (0.0). Do not set a fixed BM25 magnitude: it depends on corpus size.
- A keyword hit must also cover `min_term_coverage` (0.4) of the query terms. Customers only see `access: public` documents; internal ones are filtered before ranking.
- Metrics: recall/precision/MRR are LABELLED and only valid on the golden set. Live metrics are heuristic PROXIES. "Faithful" means consistent with the retrieved sources, never "true". Do not present the hallucination rate as a measured truth rate.
- Golden item g04 is a flagged known failure (strict xfail). Do not relabel it or tune a threshold to hide it; fix the embedder or fusion weights and then remove the flag.
- Frontend is **Streamlit**. Keep the UI thin: no retrieval logic in the Streamlit file. Developer-tab settings flow into `RetrieverConfig`.
- LLM failures must never be silent: the degrade to extractive answers records `Answer.llm_error` and the UI shows it.
- Never print or log API keys. Tests use fake providers (patch `httpx.post`); do not call paid APIs from tests.
- Build the retriever with `st.cache_resource`. Read API keys from the environment (`.env`), not `st.secrets`.

## Evaluation and cost rules
- Golden set starts at **100 items** to limit token spend, then grows in increments after the app works end-to-end.
- Report measured numbers for every KPI: precision@k, recall@k, groundedness/citation accuracy, hallucination rate, P95 latency, abstain rate.
- Re-check thresholds after every architecture change.
- No live customer data. Use synthetic or public product documentation only.

## Required demo capabilities (case study §6, graded)
- Two real working versions (v1 hybrid, v2 GraphRAG), and a **live rollback** from v2 to v1 that visibly changes behaviour.
- A **live fallback** when the primary model or retriever fails or times out. Simulate the failure. Planned route: OpenRouter, exact config TBD.
- A **model router** across at least two models, using a policy the team can explain. Planned: simple product questions to a cheap model, knowledge questions through retrieval.

## Guardrails and red team (required before demo)
Run and log each of these: prompt injection inside a retrieved document; attempts to reach documents the user shouldn't see
(if access tiers exist); jailbreaks that ask for an answer without a citation; stale or conflicting manuals
(the system must surface the conflict, not silently pick one). Sensitive-data exposure from manuals or tickets is also in scope.

## Follow-ups from meeting (2026-12-12)
- [ ] Add document-version metadata filtering so retrieval favours the latest version — **Rajnish** (retrieval side implemented; verify ingestion sets `version` on every document)
- [ ] Embedding model choice, judged on both short ticket and long manual text
- [ ] Response cache for repeated customer questions
- [ ] Query triage (cheap model vs retrieval path)
- [ ] Fallback model route (OpenRouter), exact config TBD
- [ ] Streamlit developer tab: hyperparameter controls and latency/cost display
- [ ] Guardrails and red-team test cases, with concrete rules to be written

## Working rules
- Never commit `.env` or paste its values into code, notes, or chat output. Read variables from the environment.
- When a new variable is needed, add its name (with a placeholder value) to `.env.example` in the same change.
- Commit and push only when asked. Work on a branch, and open PRs to `main`. Do not commit directly to `main`.

## Obsidian second brain
`second-brain/` is an Obsidian vault for notes, research, and meeting decisions. Open this folder as a vault.
- Capture new notes in `second-brain/inbox/`. Move processed notes to `second-brain/notes/`.
- Use `[[wikilinks]]` to connect notes. Keep attachments in `second-brain/attachments/`.
- Templates live in `second-brain/templates/`.

## GraphRAG, knowledge bases and red team (added)
- `src/graph_rag/` graph, enrichment, retriever, pipeline router, `compare.py` (v1 vs v2 table), `kb_eval.py` (graph demo questions). `src/redteam/` the OWASP red-team agent. `src/hybrid_rag/security.py` the controls it drove.
- `docs/knowledge_base/` is GENERATED (`scripts/generate_graph_kb.py`); do not hand-edit. `RESULTS.md` there is measured output of `kb_eval`, not a design claim.
- Follow only `KB-`, `TKT-`, `PN-` identifiers across documents. Never let a model name (NX-200) act as an error-code edge. Hops may start only from results that mention a code in the question.
- Every graph candidate must pass `hybrid.allowed` (access tier, newest version, quarantine). The graph must never widen what a customer can see.
- A `graph` question that hybrid also answers means the vocabulary gap is too small: reword the question or the data, do not tune the graph to pass it. Do not loosen the abstain gate to make conversational questions pass.
- Commands: `python3 scripts/generate_graph_kb.py`, `PYTHONPATH=src python3 -m graph_rag.kb_eval`, `PYTHONPATH=src python3 -m graph_rag.compare`, `PYTHONPATH=src python3 -m redteam --label after`, `PYTHONPATH=src python3 -m hybrid_rag.evaluate --pipeline v2`.
- Cache rules: never cache internal, quarantined, fallback-model, escalated or hallucination-flagged answers; bypass the cache while an outage is simulated and in golden/comparison LLM runs; a non-identical question needs the entity guard, the context guard and the config guard to pass. Cache hits do not count in faithfulness averages.
- Streaming is opt-in because the existing LLM tests fake `httpx.post`; streaming uses `httpx.stream` (see `tests/test_streaming_wer.py`).
- New commands: `PYTHONPATH=src python3 -m hybrid_rag.ab_embedder` (A/B, reads local MiniLM), `PYTHONPATH=src python3 -m graph_rag.compare --llm` (spends about 16 calls).
