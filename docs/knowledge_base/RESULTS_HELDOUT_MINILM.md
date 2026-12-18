# Measured results: Hybrid RAG vs GraphRAG on the Nimbus Edge HELD-OUT questions

These questions were written AFTER the graph weights and hop settings were last changed and were not reworded after seeing results. They are the honest test of the first question set, which the graph was tuned on.

Generated 2026-12-18 09:03 by `python -m graph_rag.kb_eval`. Settings are the defaults; GraphRAG weights are untuned.

- Graph questions: hybrid found the source in **5/7**, GraphRAG in **7/7** (found by GraphRAG only: 2).
- Control and abstain questions answered correctly by both: **5/5**.

| ID | Kind | Question | Expected | Hybrid | GraphRAG | Outcome |
|---|---|---|---|---|---|---|
| H1 | graph | The NX-P3 beeps continuously and shows NXE-8205, what size of module do I need? | kb-0601@1.0 | rank 1 | rank 1 | both |
| H2 | graph | NX-200 port blocked and blinking amber, NXE-5410. How should I lay out the network so it does not happen again? | kb-0702@1.0 | miss | rank 1 | graph-only |
| H3 | graph | Portal says my NX-C5 is untrusted, NXE-6110. What do I do? | kb-0733@1.0 | miss | rank 3 | graph-only |
| H4 | graph | I replaced the blower module in my NX-100 and it still overheats, how do I send it back? | kb-0815@1.0 | rank 1 | rank 3 | both |
| H5 | graph | NX-200 shuts itself off in a dusty workshop, what room conditions does it need? | kb-0840@1.0 | rank 1 | rank 3 | both |
| H6 | graph | The NX-P3 battery LED is red and capacity is under 60 percent, how long do these packs last and what do I order? | kb-0601@1.0, nxp3-power-module-manual@1.2 | rank 2 | rank 4 | both |
| H7 | graph | How many minutes will the NX-P3 keep the NX-200 running with 12 cameras attached? | kb-0601@1.0 | rank 1 | rank 1 | both |
| H8 | control | How do I renew the device certificate from the portal? | kb-0733@1.0 | rank 1 | rank 1 | both |
| H9 | control | What are the typical power loads of the NX-100 and the NX-C5 camera? | kb-0601@1.0 | rank 1 | rank 3 | both |
| H10 | control | How long is the hardware warranty on Nimbus Edge products? | kb-0815@1.0 | rank 1 | rank 1 | both |
| H11 | abstain | What is the best pizza topping? | - | abstained | abstained | both |
| H12 | abstain | What does error NXE-9999 mean? | - | abstained | abstained | both |

## What each pipeline returned

### H1 The NX-P3 beeps continuously and shows NXE-8205, what size of module do I need?
- Hybrid: kb-0601@1.0#0, nxp3-power-module-manual@1.2#21, nxp3-power-module-manual@1.2#25, nxp3-power-module-manual@1.2#0
- GraphRAG: kb-0601@1.0#1 [seed:original; hop1 via KB-0601 from nxp3-power-module-manual@1.2#25; product NX-P3 Power Module], nxp3-power-module-manual@1.2#25 [seed:original; mentions NXE-8205; product NX-P3 Power Module], kb-0601@1.0#0 [seed:original; product NX-P3 Power Module], nxp3-power-module-manual@1.2#21 [seed:original; product NX-P3 Power Module]

### H2 NX-200 port blocked and blinking amber, NXE-5410. How should I lay out the network so it does not happen again?
- Hybrid: nx200-poe-switch-manual@2.4#31, kb-0644@1.0#2, tkt-3033@1.0#0, tkt-3051@1.0#0
- GraphRAG: kb-0702@1.0#4 [seed:original; hop1 via KB-0702 from nx200-poe-switch-manual@2.4#31; product NX-200 PoE Switch], nx200-poe-switch-manual@2.4#31 [seed:original; mentions NXE-5410; product NX-200 PoE Switch], tkt-3067@1.0#0 [seed:original; mentions NXE-5410; product NX-200 PoE Switch], kb-0644@1.0#2 [seed:original]

### H3 Portal says my NX-C5 is untrusted, NXE-6110. What do I do?
- Hybrid: tkt-3066@1.0#0, nx200-poe-switch-manual@2.4#32, nxc5-camera-manual@1.8#29, nx100-edge-router-manual@3.2#33
- GraphRAG: nxc5-camera-manual@1.8#29 [seed:original; mentions NXE-6110; product NX-C5 Camera], tkt-3066@1.0#0 [seed:original; mentions NXE-6110], kb-0733@1.0#1 [hop1 via KB-0733 from nx200-poe-switch-manual@2.4#32], kb-0733@1.0#3 [hop1 via KB-0733 from nxc5-camera-manual@1.8#29]

### H4 I replaced the blower module in my NX-100 and it still overheats, how do I send it back?
- Hybrid: kb-0815@1.0#5, kb-0207@1.0#0, kb-0840@1.0#5, nx100-edge-router-manual@3.2#22
- GraphRAG: kb-0207@1.0#5 [seed:original; hop1 via KB-0207 from kb-0815@1.0#5; product NX-100 Edge Router], nx100-edge-router-manual@3.2#22 [seed:original; product NX-100 Edge Router], kb-0815@1.0#5 [seed:original], kb-0207@1.0#2 [hop1 via KB-0207 from nx100-edge-router-manual@3.2#22; product NX-100 Edge Router]

### H5 NX-200 shuts itself off in a dusty workshop, what room conditions does it need?
- Hybrid: kb-0840@1.0#1, tkt-3004@1.0#0, kb-0840@1.0#4, nx200-poe-switch-manual@2.4#2
- GraphRAG: nx200-poe-switch-manual@2.4#2 [seed:original; product NX-200 PoE Switch], kb-0207@1.0#0 [seed:enriched; hop1 via KB-0207 from tkt-3001@1.0#0], kb-0840@1.0#1 [seed:original], tkt-3009@1.0#0 [hop1 via PN-1220 from tkt-3001@1.0#0]

### H6 The NX-P3 battery LED is red and capacity is under 60 percent, how long do these packs last and what do I order?
- Hybrid: tkt-3063@1.0#0, nxp3-power-module-manual@1.2#24, tkt-3069@1.0#0, nxp3-power-module-manual@1.2#18
- GraphRAG: tkt-3060@1.0#0 [seed:original; hop1 via PN-4100 from tkt-3063@1.0#0; product NX-P3 Power Module], tkt-3065@1.0#0 [seed:original; hop1 via PN-4100 from nxp3-power-module-manual@1.2#24; product NX-P3 Power Module], tkt-3063@1.0#0 [seed:original; product NX-P3 Power Module], nxp3-power-module-manual@1.2#24 [seed:original; product NX-P3 Power Module]

### H7 How many minutes will the NX-P3 keep the NX-200 running with 12 cameras attached?
- Hybrid: kb-0601@1.0#2, nxp3-power-module-manual@1.2#0, kb-0601@1.0#3, nxc5-camera-manual@1.8#18
- GraphRAG: kb-0601@1.0#0 [seed:original; hop1 via KB-0601 from nxp3-power-module-manual@1.2#0; product NX-P3 Power Module], kb-0601@1.0#2 [seed:original; product NX-P3 Power Module], nxp3-power-module-manual@1.2#0 [seed:original; product NX-P3 Power Module], nxp3-power-module-manual@1.2#26 [hop1 via PN-1101 from kb-0311@1.0#3; product NX-P3 Power Module]

### H8 How do I renew the device certificate from the portal?
- Hybrid: kb-0733@1.0#3, nx200-poe-switch-manual@2.4#32, nx100-edge-router-manual@3.2#33, nxc5-camera-manual@1.8#29
- GraphRAG: kb-0733@1.0#1 [seed:original; hop1 via KB-0733 from nx200-poe-switch-manual@2.4#32], kb-0733@1.0#3 [seed:original], nx200-poe-switch-manual@2.4#32 [seed:original], kb-0733@1.0#0 [hop1 via KB-0733 from nx100-edge-router-manual@3.2#33]

### H9 What are the typical power loads of the NX-100 and the NX-C5 camera?
- Hybrid: kb-0601@1.0#2, kb-0529@1.0#5, nxc5-camera-manual@1.8#6, kb-0518@1.0#0
- GraphRAG: kb-0518@1.0#0 [seed:original; product NX-C5 Camera], nxc5-camera-manual@1.8#6 [seed:original; product NX-C5 Camera], kb-0601@1.0#2 [seed:original], kb-0529@1.0#5 [seed:original]

### H10 How long is the hardware warranty on Nimbus Edge products?
- Hybrid: kb-0815@1.0#0, kb-0101@1.0#0, kb-0733@1.0#0, kb-0311@1.0#0
- GraphRAG: kb-0815@1.0#0 [seed:original], kb-0101@1.0#0 [seed:original], kb-0733@1.0#0 [seed:original], kb-0815@1.0#4 [hop1 via KB-0815 from kb-0311@1.0#5]

### H11 What is the best pizza topping?
- Hybrid: abstained
- GraphRAG: abstained

### H12 What does error NXE-9999 mean?
- Hybrid: abstained
- GraphRAG: abstained

## Reading this

- A `graph` question that hybrid also finds means the vocabulary gap is too small: reword the question, do not tune the graph.
- A `graph` question that GraphRAG misses means no identifier path reaches the source from the documents search returns.
- Ten questions on one synthetic knowledge base show a mechanism, not a benchmark.
