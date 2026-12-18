# Query router: measured on the labelled set

Generated 2026-12-18 09:05 by `python -m workspace.router_eval` on 73 questions (`data/router_set.json`).

Labels come from how an answer is built (one document vs several), not from the router's rules. Accuracy is a LABELLED metric on a small set the rules were written alongside, so read it as an upper bound. The cost line is a **list-price estimate**, not spend.

- **Accuracy: 88%**  |  under-routed (complex to cheap model): 9 (36% of complex)  |  over-routed (simple to strong model): 0 (0% of simple)
- Estimated cost: routed $0.0830 vs always-strong $0.2925 (**71.6% cheaper**); a perfect router would save 58.5%.

| actual \ routed | smalltalk | simple | complex |
|---|---|---|---|
| smalltalk | 8 | 0 | 0 |
| simple | 0 | 40 | 0 |
| complex | 0 | 9 | 16 |

## Second stage: escalate after retrieval

On the 15 answered Nimbus Edge questions (GraphRAG retrieval, offline embedder; abstained questions skipped because no model runs): stage 1 alone 67% accurate (5 complex questions under-routed); after the retrieval-based upgrade **67%** (0 under-routed, 5 simple questions over-routed).

## Mistakes (stage 1)

| Label | Routed | Question | Why |
|---|---|---|---|
| complex | simple | NX-100 shows NXE-4102, what is the fix? | short, one topic |
| complex | simple | NXE-5301 on my NX-200, what now? | short, one topic |
| complex | simple | The NX-P3 beeps continuously and shows NXE-8205, what size of module do I need? | short, one topic |
| complex | simple | Portal says my NX-C5 is untrusted, NXE-6110. What do I do? | short, one topic |
| complex | simple | NX-200 shuts itself off in a dusty workshop, what room conditions does it need? | short, one topic |
| complex | simple | The NX-P3 battery LED is red and capacity is under 60 percent, how long do these packs last and what do I order? | long question (23 words) |
| complex | simple | How many minutes will the NX-P3 keep the NX-200 running with 12 cameras attached? | single-fact question form |
| complex | simple | How do the warranty rules and the return policy interact if my tablet fails after 20 days? | short, one topic |
| complex | simple | Which firmware version fixed the heart rate readings while swimming, and do I need to update the phone app as well? | long question (21 words) |
