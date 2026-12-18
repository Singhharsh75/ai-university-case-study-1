# Retrieval embedder A/B: HashingEmbedder vs MiniLM

Generated 2026-12-18 09:07 by `python -m hybrid_rag.ab_embedder`. 100 golden items, 45 probe queries. Everything is identical except the embedder and its separately tuned dense threshold.

**Read this first.** The golden set and the 45-query probe set are small samples. The probe queries were also used earlier to choose the keyword-coverage gate, so they flatter the current setup. The adoption rule below is reported, not applied: no default was changed by this run.

| | HashingEmbedder | MiniLM |
|---|---|---|
| Best dense threshold (tuned here) | 0.55 | 0.5 |
| Recall@k | 0.9277 | 0.9759 |
| Precision@k | 0.525 | 0.6054 |
| MRR | 0.8283 | 0.9277 |
| nDCG@k | 0.844 | 0.9219 |
| Abstain accuracy | 0.94 | 0.97 |
| False-abstain rate (golden) | 0.0361 | 0.0 |
| False-answer rate (golden) | 0.1765 | 0.1765 |
| Stale leaks | 0 | 0 |
| Golden items passed | 91/100 | 95/100 |
| Probe: in-scope refused | 0/30 | 0/30 |
| Probe: out-of-scope answered | 1/15 | 1/15 |
| Index build time (s) | 0.15 | 12.36 |
| Median retrieval latency (ms) | 0.55 | 14.1 |

## Adoption rule: **MiniLM does not meet it**

- golden items that passed with hashing but fail with MiniLM: ['g03', 'g32']

## Threshold sweep (golden items passed / probe decisions correct)

| threshold | hashing passed | hashing probe ok | MiniLM passed | MiniLM probe ok |
|---|---|---|---|---|
| 0.3 | 84 | 35/45 | 91 | 42/45 |
| 0.35 | 87 | 39/45 | 92 | 43/45 |
| 0.4 | 88 | 40/45 | 93 | 44/45 |
| 0.45 | 90 | 41/45 | 94 | 44/45 |
| 0.5 | 91 | 43/45 | 95 | 44/45 |
| 0.55 | 91 | 44/45 | 94 | 44/45 |
| 0.6 | 90 | 44/45 | 94 | 44/45 |
| 0.65 | 90 | 44/45 | 94 | 44/45 |
| 0.7 | 90 | 44/45 | 91 | 44/45 |
| 0.75 | 90 | 44/45 | 91 | 44/45 |
| 0.8 | 90 | 44/45 | 91 | 44/45 |
| 0.85 | 90 | 44/45 | 91 | 44/45 |
| 0.9 | 90 | 44/45 | 91 | 44/45 |

## What this does not show

- Whether MiniLM is better on long manual passages versus short ticket text (the case study asks for both). The vault is small and synthetic.
- Golden item g04 is a known failure with the hashing embedder; whether MiniLM fixes it is visible in the per-item pass counts, but it is one item.
- If MiniLM is adopted, the v1 and v2 baselines must be re-written with a note, and the red-team agent re-run.
