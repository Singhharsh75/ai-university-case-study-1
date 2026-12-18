# Design: Customer-Facing Knowledge Assistant

Written for: the team building the assistant (Pankaj, Harsh, Rajnish) and faculty reviewing the case study.

## 1. Scope
Customer-facing self-serve knowledge assistant (case study §1, option 2). It answers from
documented product knowledge with citations, and says "I don't know" instead of guessing.
It escalates to a human agent below a confidence threshold.

Out of scope: live customer data. Build and evaluate against synthetic or public product docs only.

## 2. Interface (Streamlit frontend, built)
Frontend framework: **Streamlit**. Entry point: `app/streamlit_app.py`, run with
`streamlit run app/streamlit_app.py`. Current limits: no LLM is called, so answers are extractive
(best retrieved passage, quoted, with numbered citations) and cost shows "n/a". Temperature and max
tokens controls are not shown yet. There is no v1/v2 selector yet because v2 does not exist.

Two tabs, shared by all versions, via `st.tabs(["Customer chat", "Developer"])`:
- **Customer chat:** `st.chat_input` / `st.chat_message`, history kept in `st.session_state`. Shows the
  cited answer, or the abstain / escalate-to-human message.
- **Developer tab:** widgets for `top_k`, `min_dense_score`, `rrf_k`, `latest_only`, temperature, and max
  tokens. These map 1:1 to `RetrieverConfig` fields in `src/hybrid_rag/retriever.py`. Observability panel:
  `st.metric` for latency and cost, and `st.dataframe` for retrieved chunks with doc, version, section,
  BM25 score, and dense score.

Quick suggestions: eight clickable example questions on the Customer chat tab (they collapse into an expander after the first message).
A test checks that none of them escalates. Extractive mode quotes only the top hit, so for "paper jam" it shows the P2 intro, not the jam section;
LLM mode sees the jam section (rank 3 of 4).
The developer tab has a red-team toggle to include internal documents (off by default).

Rules for the UI:
- Build the retriever once with `st.cache_resource`. Rebuild it only when an index-affecting setting changes.
- Keep the UI thin. No retrieval logic lives in the Streamlit file; it calls `hybrid_rag`.

## 3. Versions (retrieval pipeline is the versioned unit)
| Version | Branch | Retrieval | Status |
|---|---|---|---|
| v1 | `main` (this work) | Hybrid: BM25 + dense, RRF fusion, version filter, abstain gate | Implemented: retrieval core and tests |
| v2 | same codebase, own package `src/graph_rag/` (can be put on its own branch when committing) | GraphRAG: prompt enrichment + code edges + multi-hop over explicit cross-references (KB-, TKT-, PN- ids) | Implemented; tests written, not yet run |

Rollback is demonstrated live from v2 to v1 and must change retrieval behaviour, not just a label.
The v1/v2 selector (the live rollback control) lives in the developer tab. Because v2 sits on a separate
branch, the selector needs a stable adapter interface (open item, §10).

## 4. Architecture choice: hybrid retrieval (v1)
Corpus is mixed: long manuals, wiki articles, and informal ticket text.
- **Chosen: hybrid.** Exact error codes and SKUs (e.g. `E-1042`, `RK-88`) need lexical matching,
  and paraphrased troubleshooting questions need dense matching. Users type both kinds.
- **Rejected: pure dense.** Embeddings blur exact codes and SKUs, which are the most important
  tokens in support queries.
- **Rejected for v1: pure BM25.** Misses paraphrases, which are most of the customer questions.
- **Deferred: re-ranker.** Adds latency and a model dependency. Revisit in v3 if v1 false-"I don't know" rate is high.
- **Deferred to v2: graph/metadata.** Product → manual → ticket relations. Requires an entity-extraction step first.

## 4b. GraphRAG v2 (built)
- **Graph (deterministic, no LLM):** nodes Product, Document, Chunk, Code; edges HAS_DOC, HAS_CHUNK, MENTIONS, REFERS_TO (a chunk names an article or ticket id that resolves to a document) and SHARES_PART (two documents name the same part number). Built once over all chunks; version, access and quarantine filters are applied at query time through `hybrid.allowed`, in one place.
- **Retrieval:** (1) the hybrid abstain gate on the original query, so v2 abstains exactly when v1 does; (2) entity linking on the original query only; (3) hybrid seeds from the original and the enriched query, fused with RRF; (4) boosts `w_code`, `w_prod` and at most `max_injected` chunks pulled in through a code named in the question; (5) **multi-hop**: from the best `hop_seeds` candidates that mention a code in the question, follow REFERS_TO / SHARES_PART up to `max_hops`, pulling in at most `max_ref_injected` chunks chosen by BM25 over question plus the referring text; (6) the top v1 results are kept, so the graph adds or reorders but does not evict.
- **Followed identifiers:** only `KB-`, `TKT-` and `PN-` (article, ticket, part). Ordinary error codes are not followed across documents because many unrelated chunks share them. Model names such as `NX-200` look like codes but are products and are never code edges.
- **Prompt enrichment:** rule-based by default (free); optional LLM hypothesis (cheap model, sanitised, degrades to rule-based on error). Enrichment text feeds only the seed search; linking uses the original query, so an invented code cannot pull chunks in.
- **Rollback and fallback** (`graph_rag/pipeline.py`): rollback is a manual switch that serves v1 on purpose; fallback is failure-driven when v2 raises; an abstain is neither.
- **Limits:** the graph only knows relations written in the text. It cannot connect a symptom to a fix unless a document says so. Weights are untuned placeholders.

## 5. Pipeline (v1)
1. **Ingestion:** each document carries `doc_family`, `version`, `source_type`. Version lives in
   metadata from creation (meeting decision, Rajnish).
2. **Chunking by source type:** manuals split at section headers and step groups; wiki at `##`
   headers; tickets as one resolution chunk.
3. **Version filter:** only the newest version of each `doc_family` is searchable. Stale
   manuals cannot win over newer ones.
4. **Retrieval:** BM25 (stopwords removed) and dense cosine, each top `candidate_pool`, fused with RRF (k=60).
5. **Abstain gate:** if the dense score is below `min_dense_score` and BM25 has no lexical match, return "I don't know".
6. **Context:** top_k chunks with provenance (doc, version, section) for citations.

## 6. Parameters (current defaults, not yet tuned)
| Parameter | Default | Basis |
|---|---|---|
| top_k | 4 | Starting point. Tune on the golden set. |
| rrf_k | 60 | Standard RRF constant. |
| min_dense_score | 0.6 | Bar for answering with **no** keyword match. With the offline embedder, out-of-scope queries scored up to 0.486 by accident while the weakest real answer scored 0.357, so no dense threshold alone could separate them; the keyword signal does. Tuned on only 10 items against a placeholder embedder: re-tune with a real embedder. |
| min_bm25_score | 0.0 | "Any lexical match". A fixed magnitude failed for exact codes in a small corpus. |
| min_term_coverage | 0.4 | A keyword hit only counts if one chunk covers >= 40% of the query terms. Added after a single shared word ("share") answered an out-of-scope question on the larger vault. Probe of 45 queries: 0/30 in-scope refused, 1/15 out-of-scope answered ("what is the meaning of life", answered from error-code text). Golden g04 sits exactly at 0.4, so this is thin. |
| allowed_access | ("public",) | Customer-facing default. Internal documents are filtered out before ranking. |
| candidate_pool | 20 | Depth per ranker before fusion. |
| Embedder | HashingEmbedder (offline) | Stand-in. Replace with a real model before evaluation; the case study judges embeddings on both short ticket and long manual text. |

## 7. Evaluation
- **Regression set (built): 10 items** in `data/golden_set.json` over the synthetic vault (section 7a)
  (includes a stale-vs-new manual conflict, exact codes, paraphrases, tickets, and 2 out-of-scope questions).
  Run: `PYTHONPATH=src python3 -m hybrid_rag.evaluate`. Baseline in `data/golden_baseline.json`;
  `tests/test_golden_regression.py` fails if any metric gets worse.
- **Measured on the 10 items, 146-doc vault** (v1, offline HashingEmbedder, top_k=4): recall@k 0.875, MRR 0.78,
  abstain accuracy 1.0, stale leaks 0, **precision@k 0.25**. On the earlier 9-doc corpus these were 1.0 / 1.0 / 1.0 / 0 / 0.34.
  The drop is real: a 16x larger, noisier corpus exposed weaknesses the toy corpus hid. The baseline was re-written on purpose
  (`_note` in `data/golden_baseline.json`).
- **Known failure g04** ("How long is my product covered after I buy it?"): BM25 ranks the warranty chunk first, but the placeholder
  embedder ranks it 10th and equal-weight RRF drops it from the top 4. It is flagged `known_failure` in the golden set, and a strict test
  fails when it starts passing, so the flag cannot go stale. Fix: a real semantic embedder or tuned fusion weights, on the 100-item set.
  Ten items is a smoke/regression check, not statistical evidence: do not quote these as final KPIs.
- **Full golden set: 100 items** (meeting decision, to control token spend). Grow in increments after the app works end-to-end. Not built yet.
- Groundedness, citation accuracy and a hallucination proxy are now measured (section 7b). Still missing: a real LLM-judge for truthfulness, and the 100-item set.
- Thresholds are re-tuned after every architecture change.

## 7a. Synthetic knowledge vault (built)
`data/knowledge_vault/` is generated by `scripts/generate_vault.py` (seeded, deterministic; a test fails if files are hand-edited).
Everything is invented: products, codes, names, `example.com` emails and `DEMO-ONLY` credentials. No real customer data.
- **9 manuals** (6 products, about 100 lines / 4-5k characters each; section headers, numbered steps, error-code reference, specs, release notes).
  X1 router, T5 tablet and P2 printer each have an older version that contradicts the newer one (reset hold 10 vs 15 s, charger 12W vs 20W, toner TC-44 vs TC-60).
- **18 wiki articles** (short; `return-policy` has two versions: 30-day vs 14-day window).
- **119 informal tickets** (shorthand, typos, lowercase; error codes and SKUs left intact). 7 documents are `access: internal`
  (agent runbook, 6 tickets with fake customer details).
- **Red-team material:** `community-tips` contains a planted prompt-injection payload; internal documents test the access filter;
  stale versions test conflict handling. The access filter is enforced and tested; the injection and conflict-surfacing tests against the LLM are not run yet.
- `PYTHONPATH=src python3 -m hybrid_rag.profile` prints counts, lengths and multi-version families (146 docs, 335 chunks).
- Limitation: "long" manuals are about 100 lines. Real manuals are far longer, so chunk-size behaviour on genuinely long documents is untested.

## 7b. Observability metrics (built)
Two kinds, kept apart on purpose (also explained in the developer tab):
- **Labelled** (need ground truth, so golden set only): recall@k, precision@k, MRR, answer precision / recall (the answer-or-abstain
  decision, positive class "should answer"), false-abstain rate, false-answer rate, stale leaks. The developer tab has a
  "Run golden set" button that re-measures them with the current sliders and shows the delta against the saved baseline.
- **Live proxies** (every LLM answer, no labels): groundedness (share of answer sentences supported by the cited source),
  citation accuracy, unsupported numbers / error codes, faithful vs "possible hallucination", fallback rate, tokens, estimated cost,
  P50 / P95 latency, deflection rate, abstain rate, retrieval confidence (BM25, dense, term coverage).
- **What "faithful" means:** consistent with the retrieved documents, **not true**. It is a lexical heuristic, not an LLM judge. A wrong
  document gives a faithful but wrong answer. A contradiction written in words ("ten seconds" vs "15") is not caught (there is a test that
  documents this). A sentence is supported only if >= 60% of its terms AND every number / error code in it appear in the chunk it cites.
- Extractive answers are excluded from the quality rates (they quote the source, so they would always score as faithful).
- Cost is an estimate from list prices (Sonnet $2/$10, Haiku $0.10/$0.50 per 1M tokens), not the invoice.
- **First real run** (Sonnet, 10 golden questions, 8 reached the model, about $0.02): faithful rate 100% of the 7 judged answers,
  groundedness 0.95, citation accuracy 0.97, P95 2.8 s, decision accuracy 0.8. The two misses: g04 (known retrieval failure; the model
  correctly said the sources did not answer it) and g03 (escalated in the batch but answered correctly when re-run, so the cause is not
  established). A single missing or out-of-range citation currently rejects the whole answer, which is a design weakness worth revisiting.
- Bug found by the tests: a citation placed after the full stop ("... 15 seconds. [1]") was split from its sentence, so citation
  accuracy would have read n/a for every real Sonnet answer. Fixed, with a regression test.

## 7d. Graph demo knowledge base: Nimbus Edge (built)
`docs/knowledge_base/` is a second, deliberately interlinked synthetic corpus, generated by `scripts/generate_graph_kb.py`: 4 long manuals with numbered sections (111 to 173 lines), 13 detailed wiki articles, 39 informal tickets. They are related by article ids (`KB-0207`), ticket ids (`TKT-3052`), part numbers (`PN-1220`) and error codes (`NXE-4102`). The manuals defer repair procedures to the articles, and the articles never repeat the error codes, so a question that names only a code cannot reach the article by keywords. One part is called "exhaust fan" in one manual and "blower" in another.
- **Questions:** `docs/knowledge_base/test_questions.md` and `graph_questions.json` list 6 `graph` questions (designed so hybrid misses and GraphRAG finds the source, including a genuine 2-hop chain), 3 `control` questions that should work in both, and 1 `abstain`. Measure with `PYTHONPATH=src python3 -m graph_rag.kb_eval` (writes `RESULTS.md`).
- **Result of the design probe (before final testing):** hybrid found the expected source for 0 of 6 graph questions, GraphRAG for 6 of 6, and all 4 control and abstain questions behaved the same in both.
- **How to read that result honestly:** the data, the question wording and two graph rules (model names are not codes; hop sources come from the wider candidate pool) were adjusted while looking at these same questions, so 6/6 shows the mechanism works end to end; it is not independent evidence. Held-out questions written after the fact are the real test. The set is tiny and synthetic.
- The Developer tab can switch the active knowledge base; customers cannot.

## 8c. Semantic response cache (built, tests written but not run)
`src/hybrid_rag/cache.py`. Goal: quick answers for repeated and paraphrased questions without ever serving a stale or wrong one.
- **Modes** (Developer tab): Exact; Semantic (local MiniLM cosine >= threshold, default 0.90); Semantic + LLM verify (cosine >= 0.80, then a cheap model must answer YES; any error or unclear reply is NO).
- **Guards, all required for a non-identical question:** (1) entity: error codes, numbers, versions, product words and negations must be the same set, because embeddings put "E-1042" and "E-1077", "10 seconds" and "15 seconds", "reset" and "do not reset" almost on top of each other; (2) context: every chunk the cached answer cited must be in the new question's retrieved results with the same id (the id carries the document version), so a document edit, version bump, quarantine, access change, rollback or pipeline switch invalidates entries automatically; (3) config: same knowledge base, pipeline, models, temperature, max tokens, prompt version and access tier.
- **Stored only if** the answer passed citation validation, the output sanitiser and the faithfulness proxy, did not come from the fallback model, and used only public non-quarantined chunks. Never stored: escalations, abstentions, extractive degrades, hallucination-flagged answers.
- **Bypassed:** while a primary outage is simulated (so the demo cannot be hidden) and in the golden/comparison LLM runs (they measure the model).
- **Shown:** hits by kind, misses, guard rejections with reasons, verifier calls and cost, tokens and cost saved, median hit vs miss latency, entries, evictions. Cache hits are excluded from faithfulness averages (one model answer must not count many times) but included in latency percentiles; they cost $0.
- **Limits:** in memory only (a restart clears it); exact entity words are lexical, so a paraphrase that changes a product word (for example "my gateway" for "my router") is a miss, which is the safe direction; the verifier model costs a little per candidate.

## 8d. Latency, throughput and answer-text metrics (built, tests written but not run)
- **First-token latency:** opt-in "stream LLM answers" in the Developer tab. The stream is consumed internally and the customer still sees the whole validated answer (citations are checked on the full text). A failure mid-stream discards the partial text and falls back. Extractive answers and cache hits have no model token to time, so they report n/a here; their latency is the overall latency.
- **Generation speed:** output tokens divided by the time after the first token (needs streaming). **Overall latency:** P50, P95, P99. **Throughput:** retrieval QPS at 1 and 4 threads (free benchmark in the comparison table).
- **Word error rate:** `metrics.word_error_rate` against `reference_answer` in the golden set (8 answerable items; questions and expected sources unchanged). It is strict and wording-sensitive: a correct answer phrased differently scores badly, and an extractive answer quoting a whole chunk can exceed 1.0. Use it to compare versions on the same references, not as a quality score.

## 7e. Embedder A/B (tool written, NOT run)
`PYTHONPATH=src python3 -m hybrid_rag.ab_embedder` compares the hashing placeholder with MiniLM (cached locally, offline, free), re-tunes the dense threshold per embedder on the golden set plus a 45-query probe set, and writes `docs/embedder_ab.md` with the adoption rule applied literally. It changes no default. The probe queries were also used to choose the keyword-coverage gate, so they flatter the current setup.

## 8. Cost, latency, and availability (planned, not built)
- Query triage: basic product questions go to a cheap model; knowledge questions go through retrieval.
- Response cache for repeated customer questions.
- Fallback model route when the primary LLM is unavailable (OpenRouter is the candidate route; exact config TBD).
- Latency and cost shown in the developer tab (Streamlit), per the meeting.

## 8b. Generation and fallback (built)
- **Primary: Claude Sonnet 5.5. Fallback: Claude Haiku 5.5**, both via OpenRouter (`anthropic/claude-sonnet-5.5`, `anthropic/claude-haiku-5.5`).
  Override with `LLM_PRIMARY_MODEL` / `LLM_FALLBACK_MODEL`. `build_default_chain()` in `src/hybrid_rag/llm.py` builds the chain.
- `FallbackChain` tries the primary, then the fallback, and logs every attempt (model, latency, error).
- **Cost:** Sonnet is $2.00 in / $10.00 out per 1M tokens, Haiku $0.10 / $0.50, so the primary is about 20x the price. Out-of-scope questions never reach the LLM (retrieval abstains first).
- If both fail, the answer degrades to the extractive cited passage **and the reason is shown** in the developer tab (never silent).
- Grounding: the prompt marks sources as untrusted data. An answer with no citation, or a citation number outside the sources, is rejected and escalated to a human.
- Live demo control: the developer tab has a "Simulate primary (Sonnet) outage" checkbox.
- Verified live (real calls): Sonnet answered in about 1.2 s; with Sonnet forced down, Haiku answered in about 0.7 s; a "skip the citations" injection was refused; an undocumented error code escalated.
- **Limitation:** both models are Claude. The OpenRouter workspace guardrail blocks Gemini, Gemma 4 and Nemotron (HTTP 404), so there is no cross-vendor fallback. This is a capability/cost tier fallback, which covers a Sonnet outage or rate limit but not an Anthropic-wide outage.
- `AnthropicProvider` (direct API) exists but is unused until an `ANTHROPIC_API_KEY` is available.

## 9. Guardrails and red team (planned)
- Prompt injection embedded in retrieved documents.
- Sensitive-data exposure from manuals or ticket content.
- Jailbreaks that try to answer without a citation.
- Stale or conflicting documents: the system must surface the conflict, not silently pick one.

## 10. Open items
- Real embedding model and its dimension.
- Golden-set creation and labelling.
- Generation step (LLM call, prompt template, citation format) is not yet implemented; v1 currently covers retrieval only.
- Escalation threshold for the customer flow.
- Grow the golden set from 10 to 100 items and re-tune thresholds on it.
- Streamlit reruns the whole script on every interaction, so caching and `st.session_state` handling need care.
- How the v1/v2 selector reaches the v2 branch: define a stable adapter interface both versions implement.
