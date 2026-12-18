# Case-Study1: Enterprise Knowledge-Retrieval Assistant

Case study 1 of 4 (upGrad Enterprise / PwC Emerging Business, AI Engineer track). Brief: a retrieval-augmented
assistant for a global tech company's support desk. It must answer from documented knowledge
with a citation for every claim, and say "I don't know" rather than guess.

Chosen use case: **customer-facing self-serve knowledge assistant** that escalates to a human
below a confidence threshold. Full design: [docs/design.md](docs/design.md).

## Current state
- **Done:** hybrid retrieval v1 (BM25 + dense, RRF, latest-version filter, access-tier filter, term-coverage abstain gate);
  146-doc synthetic vault (manuals, wiki, informal tickets); 10-item golden set with baseline and regression test;
  extractive cited answers; two-tab Streamlit UI with quick-suggestion buttons; observability panel (labelled + live metrics, token/cost tracking, golden-set buttons). 84 tests pass.
- **Golden status (vault):** recall@k 0.875, precision@k 0.25, MRR 0.78, abstain 1.0, stale leaks 0. g04 is a flagged known failure (placeholder embedder + RRF).
- **LLM layer built:** Claude **Sonnet 5.5 primary, Haiku 5.5 fallback**, both via OpenRouter (`llm.py`, `build_default_chain()`). Failures are shown in the UI. Verified live; unit/UI tests use fake providers.
- **Blocked:** the OpenRouter org guardrail returns 404 for Gemini/Gemma/Nemotron, so there is no cross-vendor fallback. Do not try to bypass the guardrail.
- **Not started:** cost tracking, query triage, response cache, injection/red-team tests against the LLM, red-team log, 100-item golden set, GraphRAG v2, v1/v2 selector, model router.
- **Known weak spot:** precision@k is 0.34 at top_k=4. Dense scores come from a placeholder hashing embedder.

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
- Retrieval is the versioned unit. v2 (GraphRAG + prompt enrichment) goes on a **separate GitHub branch**, not in `main`.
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
