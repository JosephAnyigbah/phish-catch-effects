"""Build the release fingerprint after the real run.
Run:     python tools/make_release.py
Output:  release/SHA256SUMS.txt (one line per table, figure, plan and settings file)
Then:    tick release/RELEASE_CHECKLIST.md, commit, tag v1.0-results and push the tag.
The open-data file is never included. Scripts fetch it from Zenodo.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_analysis"))
import settings as S                       # noqa: E402

if S.DATA_MODE != "real":
    sys.exit('A release is built from the real run only. Set DATA_MODE = "real" first.')
files = sorted(p for p in (S.TABLES.glob("*.csv")) if not p.name.startswith("REHEARSAL_"))
files += sorted(p for p in S.FIGURES.glob("*.*") if not p.name.startswith("REHEARSAL_") and p.name != ".gitkeep")
files += [S.ROOT / f for f in S.FROZEN_FILES] + [S.FREEZE_FILE]
missing = [p for p in files if not p.exists()]
if missing or len(files) < 10:
    sys.exit("Some outputs are missing. Run every step on the real data first.")
out = S.ROOT / "release" / "SHA256SUMS.txt"
out.parent.mkdir(exist_ok=True)
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(S.ROOT).as_posix()}" for p in files]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(lines)} files fingerprinted -> release/SHA256SUMS.txt")
print("Next: tick release/RELEASE_CHECKLIST.md, then git tag v1.0-results and git push origin main --tags")
