"""Small helpers shared by the numbered scripts."""
import re
import sys
import numpy as np
import pandas as pd
import settings as S


def banner(step, what, outputs):
    print("=" * 72)
    print(f"{step}: {what}")
    print(f"Mode: {S.DATA_MODE.upper()}" + ("   (" + S.WATERMARK + ")" if S.DATA_MODE == "rehearsal" else ""))
    print("Writes: " + ", ".join(outputs))
    print("=" * 72)


def done(next_step):
    print(f"\nDone. Next: {next_step}\n")


def tag(name):
    """File names carry REHEARSAL in demo mode so demo output is never mistaken for a result."""
    return f"REHEARSAL_{name}" if S.DATA_MODE == "rehearsal" else name


def load_staff():
    path = (S.REHEARSAL_DIR / "REHEARSAL_staff.csv") if S.DATA_MODE == "rehearsal" else (S.CLEAN_DIR / "staff_clean.csv")
    if not path.exists():
        sys.exit(f"Missing {path}.\nFix: run 01_rehearsal_data.py (demo) or 02_fetch_import.py (real data) first.")
    return pd.read_csv(path)


def save_table(df, name):
    S.TABLES.mkdir(parents=True, exist_ok=True)
    out = S.TABLES / f"{tag(name)}.csv"
    df.to_csv(out, index=False)
    print(f"  table -> {out.relative_to(S.ROOT)}")
    return out


def leading_number(x):
    """'7. Strongly agree' -> 7.0, '1 (very low)' -> 1.0, 4.0 -> 4.0, '' or NaN -> NaN."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(x))
    return float(m.group(1)) if m else np.nan


def event(series):
    """Log cell -> 1 if an event happened, 0 if '--', NaN if the column is empty for that person."""
    miss = series.isna()
    t = series.astype(str).str.strip()
    out = pd.Series(np.where(t == "--", 0.0, 1.0), index=series.index)
    out[miss | (t == "")] = np.nan
    return out


def parse_timestamp(x):
    """Handles both formats found in the Sim 4 columns: Excel serial numbers and dd/mm/yyyy text.

    The serial numbers were created when a spreadsheet read 12/05/2025 as 5 December.
    So a serial date whose day is 12 or less has its day and month swapped back.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return pd.NaT
    s = str(x).strip()
    if s in ("", "--"):
        return pd.NaT
    if re.fullmatch(r"\d{5}(\.\d+)?", s):                       # Excel serial day number
        t = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(s), unit="D")
        if t.day <= 12:
            t = t.replace(month=t.day, day=t.month)
        return t
    if re.match(r"\d{2}/\d{2}/\d{4}", s):                       # day first, as in the export
        return pd.to_datetime(s, dayfirst=True, errors="coerce")
    return pd.to_datetime(s, errors="coerce")


# ---- analysis-plan freeze (replaces the OSF gate for this public-data study) ----
def plan_fingerprint():
    """SHA-256 of each frozen file. Line endings are normalised, so Windows and Colab agree.
    The DATA_MODE line of settings.py is left out, because it must change after the freeze."""
    import hashlib
    out = {}
    for rel in S.FROZEN_FILES:
        text = (S.ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
        lines = [ln.rstrip() for ln in text.split("\n") if not ln.startswith("DATA_MODE")]
        out[rel] = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return out


def read_freeze():
    if not S.FREEZE_FILE.exists():
        return None
    rows = {}
    for ln in S.FREEZE_FILE.read_text(encoding="utf-8").splitlines():
        if ln.startswith("sha256 "):
            _, digest, rel = ln.split(" ", 2)
            rows[rel.strip()] = digest
    return rows


def require_frozen_plan():
    """Real-data steps call this first. Demo runs are never blocked."""
    if S.DATA_MODE != "real":
        return
    frozen = read_freeze()
    if frozen is None:
        sys.exit("STOP: the analysis plan is not frozen.\n"
                 "Fix: set DATA_MODE back to \"rehearsal\", run python tools/freeze_plan.py, commit, "
                 f"tag {S.PLAN_TAG}, push the tag, then set DATA_MODE = \"real\" again.")
    now = plan_fingerprint()
    changed = [rel for rel in S.FROZEN_FILES if frozen.get(rel) != now[rel]]
    if changed:
        sys.exit("STOP: these frozen files changed after the freeze:\n  " + "\n  ".join(changed) +
                 "\nFix: undo the change (git checkout -- <file>). If the change is a real correction, "
                 "record it in 01_audit/deviations.md with the reason, freeze again as analysis-plan-v2, "
                 "and report the deviation in the paper.")
    print(f"Analysis plan frozen ({S.PLAN_TAG}). Fingerprint matches.")
