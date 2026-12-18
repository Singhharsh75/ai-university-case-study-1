"""Build data/router_set.json: questions labelled with the route they SHOULD take (smalltalk / simple / complex).

Labels come from how the answer is built, not from the router's rules:
  simple   the answer sits in ONE document (golden items with a single expected manual/wiki doc, and the KB control questions)
  complex  the answer needs several documents or steps (the GraphRAG 'graph' questions incl. the held-out ones, plus hand-written
           multi-document questions about the vault)
  smalltalk  greetings and thanks
    python3 scripts/generate_router_set.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
golden = json.loads((ROOT / "data" / "golden_set.json").read_text())
kb = ROOT / "docs" / "knowledge_base"
graph_q = json.loads((kb / "graph_questions.json").read_text()) + json.loads((kb / "graph_questions_heldout.json").read_text())

items = []
# simple: every third single-document answerable golden item (error codes, specs, how-to, wiki), plus the KB controls
pool = [g for g in golden if not g["should_abstain"] and g.get("category") in ("error_code", "spec", "howto", "wiki")]
for g in pool[::2]:
    items.append({"question": g["question"], "label": "simple", "source": f"golden {g['id']} ({g['category']})"})
for q in graph_q:
    if q["kind"] == "control":
        items.append({"question": q["question"], "label": "simple", "source": f"kb control {q['id']}"})
    elif q["kind"] == "graph":
        items.append({"question": q["question"], "label": "complex", "source": f"kb graph question {q['id']} ({q['hops']} hop)"})

COMPLEX = [
    "Why does my X1 router keep dropping Wi-Fi after the firmware update, and what should I change?",
    "Compare the reset procedure of X1 firmware 1.x with 2.x and tell me what changed.",
    "My P2 printer shows P-12 and P-40 together, which part do I replace and how often?",
    "After switching to TC-44 toner the P2 prints faint, is it the cartridge or the drum, and what should I do step by step?",
    "What is the difference between the 14 day and 30 day return rules, and what happens to my refund?",
    "Why does the T5 battery drain overnight, and how does the battery care advice relate to it?",
    "If the H9 hub shows H-501 and H-512 together, in what order should I check things?",
    "My X1 router shows E-2001 and E-2015 at the same time, what is the root cause and the fix?",
    "How do the warranty rules and the return policy interact if my tablet fails after 20 days?",
    "Why does the T5 charge slowly with my old charger and what changed in the newer manual?",
    "What do I need to do before recycling my watch, and what do I get afterwards?",
    "Which firmware version fixed the heart rate readings while swimming, and do I need to update the phone app as well?",
]
for q in COMPLEX:
    items.append({"question": q, "label": "complex", "source": "hand-written multi-document"})
for q in ["hi", "hello there", "thanks!", "thank you so much", "bye", "what can you do", "good morning", "help"]:
    items.append({"question": q, "label": "smalltalk", "source": "hand-written"})
(ROOT / "data" / "router_set.json").write_text(json.dumps(items, indent=1) + "\n")
from collections import Counter
print(len(items), Counter(i["label"] for i in items))
