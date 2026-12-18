# Measured results: Hybrid RAG vs GraphRAG on the Nimbus Edge questions

Generated 2026-12-18 09:03 by `python -m graph_rag.kb_eval`. Settings are the defaults; GraphRAG weights are untuned.

- Graph questions: hybrid found the source in **0/6**, GraphRAG in **5/6** (found by GraphRAG only: 5).
- Control and abstain questions answered correctly by both: **2/4**.

| ID | Kind | Question | Expected | Hybrid | GraphRAG | Outcome |
|---|---|---|---|---|---|---|
| G1 | graph | NX-100 shows NXE-4102, what is the fix? | kb-0207@1.0 | miss | rank 3 | graph-only |
| G2 | graph | NX-200 exhaust fan, reusable elsewhere? | kb-0311@1.0, nx100-edge-router-manual@3.2 | miss | miss | neither |
| G3 | graph | NX-C5 live view freezes at 2am every night, is there a permanent fix? | kb-0518@1.0 | miss | rank 2 | graph-only |
| G4 | graph | NX-200 throws NXE-5230 after I swapped the uplink. What do I need? | kb-0912@1.0 | miss | rank 1 | graph-only |
| G5 | graph | What was the lockout fix in TKT-3052? | kb-0644@1.0 | miss | rank 4 | graph-only |
| G6 | graph | NXE-5301 on my NX-200, what now? | kb-0529@1.0 | miss | rank 2 | graph-only |
| C1 | control | How do I factory reset the NX-100? | kb-0644@1.0, nx100-edge-router-manual@3.2 | rank 1 | rank 1 | both |
| C2 | control | What is the maximum PoE power per port on the NX-200? | nx200-poe-switch-manual@2.4 | rank 4 | miss | hybrid-only |
| C3 | control | What are the dimensions of the NX-C5 camera? | nxc5-camera-manual@1.8 | rank 4 | miss | hybrid-only |
| A1 | abstain | What is the weather in Berlin today? | - | abstained | abstained | both |

## What each pipeline returned

### G1 NX-100 shows NXE-4102, what is the fix?
- Hybrid: tkt-3004@1.0#0, tkt-3007@1.0#0, tkt-3008@1.0#0, tkt-3001@1.0#0
- GraphRAG: tkt-3004@1.0#0 [seed:original; mentions NXE-4102; product NX-100 Edge Router], tkt-3008@1.0#0 [seed:original; mentions NXE-4102; product NX-100 Edge Router], kb-0207@1.0#0 [seed:enriched; hop1 via KB-0207 from tkt-3001@1.0#0; product NX-100 Edge Router], tkt-3009@1.0#0 [hop1 via PN-1220 from tkt-3001@1.0#0; product NX-100 Edge Router]

### G2 NX-200 exhaust fan, reusable elsewhere?
- Hybrid: tkt-3010@1.0#0, nx200-poe-switch-manual@2.4#21, kb-0207@1.0#0, nx200-poe-switch-manual@2.4#33
- GraphRAG: tkt-3002@1.0#0 [seed:original; hop1 via PN-1220 from tkt-3010@1.0#0; product NX-200 PoE Switch], kb-0207@1.0#5 [seed:original; hop1 via KB-0207 from nx200-poe-switch-manual@2.4#21], tkt-3010@1.0#0 [seed:original; product NX-200 PoE Switch], nx200-poe-switch-manual@2.4#21 [seed:original; product NX-200 PoE Switch]

### G3 NX-C5 live view freezes at 2am every night, is there a permanent fix?
- Hybrid: tkt-3020@1.0#0, kb-0412@1.0#1, tkt-3023@1.0#0, kb-0412@1.0#0
- GraphRAG: kb-0412@1.0#3 [seed:original; hop1 via KB-0412 from tkt-3020@1.0#0; product NX-C5 Camera], kb-0518@1.0#0 [seed:enriched; hop1 via KB-0518 from tkt-3023@1.0#0; product NX-C5 Camera], tkt-3020@1.0#0 [seed:original; product NX-C5 Camera], kb-0412@1.0#1 [seed:original; product NX-C5 Camera]

### G4 NX-200 throws NXE-5230 after I swapped the uplink. What do I need?
- Hybrid: tkt-3030@1.0#0, nx200-poe-switch-manual@2.4#29, tkt-3033@1.0#0, tkt-3008@1.0#0
- GraphRAG: kb-0912@1.0#0 [seed:original; hop1 via KB-0912 from tkt-3030@1.0#0; product NX-200 PoE Switch], tkt-3030@1.0#0 [seed:original; mentions NXE-5230; product NX-200 PoE Switch], nx200-poe-switch-manual@2.4#29 [seed:original; mentions NXE-5230; product NX-200 PoE Switch], kb-0912@1.0#4 [hop1 via KB-0912 from nx200-poe-switch-manual@2.4#29; product NX-200 PoE Switch]

### G5 What was the lockout fix in TKT-3052?
- Hybrid: tkt-3052@1.0#0, kb-0412@1.0#4, tkt-3007@1.0#0, nxc5-camera-manual@1.8#12
- GraphRAG: tkt-3052@1.0#0 [seed:original; mentions TKT-3052], kb-0412@1.0#4 [seed:original], tkt-3007@1.0#0 [seed:original], kb-0644@1.0#4 [hop1 via KB-0644 from tkt-3052@1.0#0]

### G6 NXE-5301 on my NX-200, what now?
- Hybrid: tkt-3005@1.0#0, nx200-poe-switch-manual@2.4#30, tkt-3002@1.0#0, tkt-3033@1.0#0
- GraphRAG: nx200-poe-switch-manual@2.4#30 [seed:original; mentions NXE-5301; product NX-200 PoE Switch], kb-0529@1.0#0 [seed:enriched; hop1 via KB-0529 from nx200-poe-switch-manual@2.4#30; product NX-200 PoE Switch], kb-0529@1.0#6 [hop1 via KB-0529 from tkt-3040@1.0#0; product NX-200 PoE Switch], tkt-3005@1.0#0 [seed:original; product NX-200 PoE Switch]

### C1 How do I factory reset the NX-100?
- Hybrid: kb-0644@1.0#0, kb-0644@1.0#2, tkt-3051@1.0#0, kb-0644@1.0#1
- GraphRAG: kb-0644@1.0#4 [seed:original; hop1 via KB-0644 from tkt-3052@1.0#0; product NX-100 Edge Router], kb-0644@1.0#5 [seed:original; hop1 via KB-0644 from kb-0101@1.0#5; product NX-100 Edge Router], kb-0644@1.0#0 [seed:original; product NX-100 Edge Router], tkt-3051@1.0#0 [seed:original; product NX-100 Edge Router]

### C2 What is the maximum PoE power per port on the NX-200?
- Hybrid: kb-0529@1.0#0, tkt-3002@1.0#0, nxc5-camera-manual@1.8#6, nx200-poe-switch-manual@2.4#9
- GraphRAG: kb-0529@1.0#0 [seed:original; product NX-200 PoE Switch], tkt-3002@1.0#0 [seed:original; product NX-200 PoE Switch], kb-0207@1.0#0 [seed:enriched; hop1 via KB-0207 from tkt-3002@1.0#0], tkt-3010@1.0#0 [hop1 via PN-1220 from tkt-3002@1.0#0; product NX-200 PoE Switch]

### C3 What are the dimensions of the NX-C5 camera?
- Hybrid: kb-0702@1.0#0, kb-0518@1.0#0, kb-0601@1.0#2, nxc5-camera-manual@1.8#0
- GraphRAG: kb-0518@1.0#0 [seed:original; product NX-C5 Camera], kb-0702@1.0#0 [seed:original], kb-0311@1.0#4 [hop1 via PN-3402 from nxc5-camera-manual@1.8#3], nx100-edge-router-manual@3.2#12 [hop2 via PN-1330 from kb-0311@1.0#4]

### A1 What is the weather in Berlin today?
- Hybrid: abstained
- GraphRAG: abstained

## Reading this

- A `graph` question that hybrid also finds means the vocabulary gap is too small: reword the question, do not tune the graph.
- A `graph` question that GraphRAG misses means no identifier path reaches the source from the documents search returns.
- Ten questions on one synthetic knowledge base show a mechanism, not a benchmark.
