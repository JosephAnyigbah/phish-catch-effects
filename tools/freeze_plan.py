"""Freeze the analysis plan before any adjusted model runs on the real data.
Run:     python tools/freeze_plan.py          (with DATA_MODE = "rehearsal" in settings.py)
Output:  06_docs/PLAN_FREEZE.txt (a SHA-256 fingerprint of the plan, settings and decision rules)
Then:    git add -A
         git commit -m "Freeze analysis plan v1"
         git tag analysis-plan-v1
         git push origin main --tags
The pushed tag is your public, dated record that the plan came before the results.
"""
import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_analysis"))
import settings as S                                        # noqa: E402
from common import plan_fingerprint                         # noqa: E402

if S.DATA_MODE != "rehearsal":
    sys.exit('Freeze with DATA_MODE = "rehearsal". Change it to "real" only after the tag is pushed.')
plan = (S.ROOT / "06_docs" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
if "CHECK" in plan.split("## Deviations")[0]:
    sys.exit("06_docs/ANALYSIS_PLAN.md still has CHECK lines above the Deviations section. Fill them first.")
if S.FREEZE_FILE.exists():
    sys.exit(f"{S.FREEZE_FILE.name} already exists. A second freeze needs a new tag (analysis-plan-v2) "
             "and a line in 01_audit/deviations.md. Delete the old file only after that line is written.")
try:
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=S.ROOT, capture_output=True,
                          text=True).stdout.strip() or "no git commit found"
except FileNotFoundError:
    head = "git not installed"
lines = [f"Analysis plan freeze for {S.PLAN_TAG}",
         f"Frozen at (UTC): {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M}",
         f"Parent commit: {head}",
         f"Margin: {S.MARGIN} ({S.MARGIN_ANCHOR})",
         f"Confirmatory family (Holm): {', '.join(S.CONFIRMATORY)}",
         ""]
lines += [f"sha256 {digest} {rel}" for rel, digest in plan_fingerprint().items()]
S.FREEZE_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\nWritten: 06_docs/{S.FREEZE_FILE.name}")
print(f"Next: git add -A, git commit -m \"Freeze analysis plan v1\", git tag {S.PLAN_TAG}, "
      "git push origin main --tags")
