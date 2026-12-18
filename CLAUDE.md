# Case-Study1: Enterprise Knowledge-Retrieval Assistant

Case study 1 of 4 (upGrad Enterprise / PwC Emerging Business, AI Engineer track). Brief: a retrieval-augmented
assistant for a global tech company's support desk. It must answer from documented knowledge
with a citation for every claim, and say "I don't know" rather than guess.

Chosen use case: **customer-facing self-serve knowledge assistant** that escalates to a human
below a confidence threshold. Full design: [docs/design.md](docs/design.md).

## Current state (updated 2026-12-18, branch `complete-evals-router`)
- **Tests:** all green (run `python3 -m pytest -q tests`; needs `pip install pytest`). The earlier "written but not run" warning is obsolete.
- **Built:** hybrid retrieval v1; GraphRAG v2 (`src/graph_rag/`); Standard/Hybrid/GraphRAG chat modes; Streamlit pages AI Chat, Document Library, Knowledge Graph, **Evaluation**, Conversation History, Settings, plus the passcode-protected Developer page; Sonnet-primary / Haiku-fallback LLM layer with live fallback simulation; semantic response cache; streaming metrics; WER; security controls and the OWASP red-team agent (0 vulnerable, 30 defended, offline).
- **Model router (built):** `src/workspace/router.py`. Rule-based triage (small talk -> no model; single-fact -> cheap model; multi-document/multi-step -> strong model) plus a second stage that upgrades to the strong model when retrieval followed a graph link. Each route's chain has the other model as fallback. Off by default; Developer > Generation toggle `use_router`; `answer_question(use_router=True)`. Labelled eval `data/router_set.json` (73 questions): 87.7% accurate, 0 over-routed, 9 under-routed by wording alone (all Nimbus-style questions whose complexity lives in the documents); stage 2 removes under-routing at the cost of over-routing. Savings are a list-price ESTIMATE.
- **Golden set (built):** 100 items (`scripts/generate_golden.py`; g01-g10 untouched; 25 error codes, 9 specs, 11 how-tos, 22 wiki, 8 tickets, 15 should-abstain). Every new item's evidence phrase is asserted against the vault. Baselines were rewritten (10 -> 100 items) with a `_note`.
- **Measured (offline HashingEmbedder):** v1 passed 90/100, recall@k 0.916, MRR 0.816, false-answer 0.176; v2 passed 89/100, recall 0.904, MRR 0.843; Standard (dense only) 30/100. 11 documented failures, all flagged `known_failure` / `known_failure_v2` with a diagnosis; no unexpected failures.
- **Measured (MiniLM, dense bar 0.5):** Standard 93/100, v1 95/100, v2 95/100. False-answer: Standard 0.06, hybrid 0.18 (the keyword gate lets g90/g91/g97 through). Embedder A/B (`docs/embedder_ab.md`): MiniLM is better on every aggregate but FAILS the strict adoption rule (g03 and g32 regress), so the default is still hashing. Adopting MiniLM is a team decision and needs baselines rewritten and the red team re-run.
- **GraphRAG, honest numbers:** tuned Nimbus questions: hybrid 0/6, graph 6/6. **Held-out** (`docs/knowledge_base/graph_questions_heldout.json`, written after tuning, never reworded): hybrid 2/7, graph 3/7 with hashing (4 are refused by both: keyword gate); hybrid 5/7, graph 7/7 with MiniLM. With MiniLM, v2 misses two direct controls (C2, C3) that hybrid answers: a known v2 defect. The 6/6 was overfit.
- **Chunking fix:** each manual error-code entry is its own chunk and names the product (`corpus.py`). This fixed every error-code failure (recall 0.855 -> 0.916). `code_bm25_boost` exists but is OFF (1.0): the sweep cost one passing item.
- **Evaluation page / suite:** `python3 -m hybrid_rag.eval_suite [--full]` writes `data/eval_results.json`, shown on the Evaluation page.
- **LLM eval, MEASURED 2026-12-18 (real key, Sonnet 5.5 primary, 100 golden items, about $0.18 per pipeline):** v1 decision accuracy 0.84, groundedness 0.84, citation accuracy 0.85, faithful 0.67 / flagged 0.33, P95 end-to-end 1.69 s, 0 fallbacks; v2 0.84, 0.85, 0.87, 0.64 / 0.36, 1.64 s. These are PROXIES: the flag is lexical and over-strict (it flagged correct answers that paraphrase or cite several tickets), so treat the flagged rate as an upper bound, not a hallucination count. v1 vs v2 is a tie within noise. Files: `data/eval_results_llm_v1.json`, `_v2.json`. A bug was fixed on the way: numbered-list markers ("1.") were counted as invented numbers.
- **Live checks with the real key:** fallback works (primary outage simulated -> Haiku answered); router works (simple -> Haiku $0.00013, complex -> Sonnet). One complex question (E-2001 + E-2015 together) escalated: the vault has no single document explaining both together.
- **Answerability gate (built, measured 2026-12-18):** `src/hybrid_rag/answerability.py`, `GatedRetriever` wraps any retriever. Cross-encoder fast path (score >= 3.0 skips the model), else a cheap-model YES/NO judge; an unusable verdict fails OPEN and is shown in the trace. On by default in LLM answer mode with a key (`ANSWERABILITY_CHECK=on|off`, Developer toggle); tests turn it off in conftest. Result on 100 items: false-answer rate 0.176 -> 0.0 for v1 and v2 (g90, g91, g97 fixed, none left); cost about $0.002 for the whole run, median +745 ms when judged, +82 ms on the fast path. The price: false-abstain 0.048 -> 0.157, because the doc-level labels hid a retrieval gap: the right DOCUMENT is returned but not the CHUNK with the answer (new metric `evidence_recall_at_k` 0.73 vs doc-level 0.92). 7 of the 10 added refusals are justified (answer chunk absent), 3 are the intended ones, 1 is a real judge error (g39). The golden regression tests and baselines stay on the UNGATED pipelines; g90/g91/g97 keep their `known_failure` flags there. Eval: `python3 -m hybrid_rag.eval_suite --answerability` -> `data/eval_results_answerability.json`. Higher top_k only partly helps (answer-chunk recall 0.83 at top_k 10, precision falls); a semantic embedder is the better fix.
- **Not built / open:** tuned graph weights (still placeholders); chunk-level retrieval quality (see gate note); fix v2's MiniLM control misses; embedder decision; red team has not been re-run since the chunking change (run `PYTHONPATH=src python3 -m redteam --label after`); a stricter, sentence-level groundedness check (the proxy over-flags); streaming TTFT and cache-hit measurements with the real key.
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
- `src/hybrid_rag/eval_suite.py` — runs every offline eval into `data/eval_results.json` (shown on the Evaluation page)
- `src/workspace/router.py`, `router_eval.py` — model router and its labelled eval
- `app/ui/page_eval.py` — Evaluation page (display only)
- `src/hybrid_rag/metrics.py` — live answer-quality proxies (groundedness, citation accuracy, faithfulness) and session summary
- `data/` — 100-item golden set (`golden_set.json`, generated by `scripts/generate_golden.py`), baselines, `router_set.json`, `eval_results.json`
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
PYTHONPATH=src python3 -m hybrid_rag.evaluate --write-baseline   # only after an intentional retrieval change (keeps the baseline's _note)
PYTHONPATH=src python3 -m hybrid_rag.eval_suite --full           # every offline eval -> data/eval_results.json (Evaluation page)
PYTHONPATH=src python3 -m workspace.router_eval                  # router accuracy, confusion matrix, cost estimate
PYTHONPATH=src python3 -m graph_rag.kb_eval --heldout [--minilm]  # held-out graph questions
python3 scripts/generate_golden.py                               # regenerate the 100-item golden set (g01-g10 kept)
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
- Golden set is **100 items** (built). Grow it only with the generator, and keep failing items flagged with a diagnosis rather than relabelled.
- Held-out sets are for honest reporting: never reword a held-out question after seeing its result.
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
