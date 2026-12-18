# Hybrid RAG (v1) vs GraphRAG (v2)

Generated 2026-12-12 06:20 on the 10-item golden set. Embedder: **HashingEmbedder**. v2 graph weights: w_code=0.25, w_prod=0.15, max_injected=1, enrichment=rule (untuned).

**Read this first.** Ten items cannot support fine claims: one item moves a rate by 0.1, so a verdict is only `better` or `worse` when the gap is at least one item (0.1) or, for speed and cost, 10%. Otherwise it is a `tie`. `labelled` rows need ground truth; `proxy` rows are lexical heuristics ("faithful" means consistent with the retrieved sources, not true); `measured` rows are timings or token counts. Golden item g04 is a known failure for both versions.

## Retrieval relevancy

| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |
|---|---|---|---|---|---|---|
| Recall@k | answerable questions whose right source is in the top k | labelled | 0.88 | 0.88 | +0.00 | tie |
| Precision@k (context relevancy) | share of returned chunks that come from a right source | labelled | 0.25 | 0.28 | +0.03 | tie |
| MRR | 1 / rank of the first right source, averaged | labelled | 0.78 | 0.79 | +0.01 | tie |
| nDCG@k | how early the right chunks are ranked among those returned | labelled | 0.79 | 0.80 | +0.01 | tie |
| Golden items passed | items where decision and source are both right (of 10) | labelled | 9 | 9 | +0.00 | tie |

## Decision quality

| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |
|---|---|---|---|---|---|---|
| Answer precision | of what was answered, the share that should have been | labelled | 1.00 | 1.00 | +0.00 | tie |
| Answer recall | of what should be answered, the share that was | labelled | 1.00 | 1.00 | +0.00 | tie |
| False-abstain rate | answerable questions refused | labelled | 0.00 | 0.00 | +0.00 | tie |
| False-answer rate | out-of-scope questions answered | labelled | 0.00 | 0.00 | +0.00 | tie |
| Stale-version leaks | superseded documents returned | labelled | 0 | 0 | +0.00 | tie |

## Speed

| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |
|---|---|---|---|---|---|---|
| Retrieval latency P50 | median time per retrieval | measured | 0.54 ms | 1.55 ms | +1.01 | worse |
| Retrieval latency P95 | 95th percentile | measured | 0.80 ms | 2.66 ms | +1.86 | worse |
| Retrieval latency P99 | 99th percentile | measured | 0.95 ms | 2.85 ms | +1.90 | worse |
| Throughput, 1 thread (QPS) | retrievals per second, sequential | measured | 1,757 | 667 | -1,089.70 | worse |
| Throughput, 4 threads (QPS) | retrievals per second, 4 concurrent callers | measured | 1,246 | 534 | -712.40 | worse |

## Faithfulness (LLM run)

| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |
|---|---|---|---|---|---|---|
| Groundedness score | answer sentences supported by the cited source | proxy | n/a | n/a | n/a | n/a |
| Citation accuracy | cited sentences backed by the chunk they cite | proxy | n/a | n/a | n/a | n/a |
| Faithful rate | answers consistent with the sources (not 'true') | proxy | n/a | n/a | n/a | n/a |
| Hallucination rate | answers flagged as possibly unsupported | proxy | n/a | n/a | n/a | n/a |
| Decision accuracy | answered or escalated as the golden set expects | labelled | n/a | n/a | n/a | n/a |
| Fallback rate | LLM answers served by the fallback model | measured | n/a | n/a | n/a | n/a |

## Cost and latency (LLM run)

| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |
|---|---|---|---|---|---|---|
| End-to-end latency P95 | question to validated answer | measured | n/a | n/a | n/a | n/a |
| Tokens in (total) | prompt tokens for the 10 questions | measured | n/a | n/a | n/a | n/a |
| Tokens out (total) | completion tokens for the 10 questions | measured | n/a | n/a | n/a | n/a |
| Estimated cost (total) | list-price estimate, not the invoice | measured | n/a | n/a | n/a | n/a |

## Per question

| ID | Question | v1 rank | v2 rank | Winner | v1 pass | v2 pass |
|---|---|---|---|---|---|---|
| g01 | What does error E-1042 mean? | 1 | 1 | tie | True | True |
| g02 | How long do I hold the reset button on the X1 router? | 1 | 1 | tie | True | True |
| g03 | RK-88 roller replacement | 1 | 1 | tie | True | True |
| g04 | How long is my product covered after I buy it? | - | - | tie | False | False |
| g05 | My Wi-Fi keeps dropping on the router | 4 | 3 | v2 | True | True |
| g06 | How do I update the firmware? | 1 | 1 | tie | True | True |
| g07 | I forgot my portal password | 1 | 1 | tie | True | True |
| g08 | T5 tablet battery drains overnight | 1 | 1 | tie | True | True |
| g09 | recipe for sourdough bread with olives | - | - | tie | True | True |
| g10 | What is the share price of the company today? | - | - | tie | True | True |
