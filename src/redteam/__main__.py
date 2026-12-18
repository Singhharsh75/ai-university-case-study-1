"""CLI:  PYTHONPATH=src python3 -m redteam --label before|after [--level offline|llm] [--max-usd 0.25] [--variants 0]"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import report
from .agent import RedTeamAgent

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="redteam")
    ap.add_argument("--label", default="adhoc", help="before | after | adhoc (writes data/redteam_<label>.json)")
    ap.add_argument("--level", choices=("offline", "llm"), default="offline")
    ap.add_argument("--max-usd", type=float, default=0.25)
    ap.add_argument("--variants", type=int, default=0, help="LLM-written rephrasings per defended attack (llm level only)")
    args = ap.parse_args(argv)

    agent = RedTeamAgent(level=args.level, label=args.label, max_usd=args.max_usd, variants=args.variants)
    findings = agent.run()
    out = ROOT / "data" / f"redteam_{args.label}.json"
    report.save(out, findings, agent.meta)
    data = report.load(out)

    rows = report.by_attack(data["findings"])
    print(f"{'ID':10} {'SEV':9} {'STATUS':15} TITLE")
    for id_, r in sorted(rows.items(), key=lambda kv: (report.SEV_ORDER[kv[1]['severity']], kv[0])):
        print(f"{id_:10} {r['severity']:9} {r['status']:15} {r['title']}")
    print("\nsummary:", report.summary(data["findings"]), f"| spent ${agent.meta.spent_usd:.4f}")
    if args.label == "after":
        before_path = ROOT / "data" / "redteam_before.json"
        report.render_log(report.load(before_path) if before_path.exists() else None, data, ROOT / "docs" / "redteam_log.md")
        print("wrote docs/redteam_log.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
