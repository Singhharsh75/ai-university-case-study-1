# Nimbus Edge knowledge base (synthetic)

A second, deliberately interlinked knowledge base used to demonstrate GraphRAG against hybrid search. Everything here is invented. Four long manuals, twelve detailed wiki articles and informal tickets, linked by:

- **article ids** `KB-0207` (manuals and tickets say "see KB-0207")
- **ticket ids** `TKT-3052`
- **part numbers** `PN-1220` (the same part is called "blower" in one document and "exhaust fan" in another)
- **error codes** `NXE-4102` (in manuals' section 8 and in many tickets, never in the articles)

Files with front matter are documents; `graph_questions.json` / `test_questions.md` list the test questions. Regenerate with `python3 scripts/generate_graph_kb.py` (deterministic). Do not hand-edit generated files.
