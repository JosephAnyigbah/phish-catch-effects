# phish-catch-effects

Who is helped or harmed by being caught in a phishing simulation? This repository rebuilds the
open data of George et al. (2027, IEEE S&P, data: https://doi.org/10.5281/zenodo.18503743) and
estimates the effect of being caught on later clicking, compromise and reporting with double
machine learning. Open data only. Claims are made for that one university.

Group: Nahimatu Ayippey (causal arm), Joseph Edem Anyigbah (benchmark model), Grace Badu Gyimah
(null plan, positive control and release). Supervisor: Dr Eric Opoku Osei.

## Quick start (demo on rehearsal data, about 1 to 2 minutes)

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
python 04_analysis/00_check_env.py
python -m pytest -q
python run_demo.py
```

Every demo number is **SYNTHETIC DEMO DATA - not a result**. Remove demo outputs with
`python run_demo.py --clean` before the real run. R is no longer needed.

## Freeze the plan, then run the real data

```
python run_demo.py --clean
python tools/freeze_plan.py                 # DATA_MODE must still be "rehearsal"
git add -A
git commit -m "Freeze analysis plan v1"
git tag analysis-plan-v1
git push origin main --tags
```

Then set `DATA_MODE = "real"` in `04_analysis/settings.py` (the only line you may change) and run:

```
python 04_analysis/03_screening.py
python 04_analysis/04_benchmark_fiml.py
python 04_analysis/06_causal_dml.py
python 04_analysis/06b_positive_control.py
python 04_analysis/08_figures.py
python tools/make_release.py
```

`03_data/clean/staff_clean.csv` from your earlier import is reused. Do not download again.
Steps 04, 06 and 06b stop if the plan, the settings or the decision rules changed after the freeze.

## Step table

| Step | Script | What it does | Writes | Answers |
|---|---|---|---|---|
| 00 | `04_analysis/00_check_env.py` | Checks Python, packages, memory and disk | screen only | setup |
| 01 | `04_analysis/01_rehearsal_data.py` | Builds rehearsal data from the paper's numbers | `03_data/rehearsal/` | demo |
| 02 | `04_analysis/02_fetch_import.py` | Fetches the Zenodo zip, checks its md5, builds the clean table and both sample rules | `03_data/clean/staff_clean.csv` | all |
| 03 | `04_analysis/03_screening.py` | Sample sizes, behaviour rates, planned missingness, correlations | T0, T0b, T5a | data section |
| 04 | `04_analysis/04_benchmark_fiml.py` | Rebuilds the baseline path model (FIML, robust SEs) and marks each path replicated or not | T1 | baseline rung |
| 06 | `04_analysis/06_causal_dml.py` | Average effects, H1 to H4 with Holm, equivalence and verdicts, group effects, page contrast, sensitivity, refuters, causal forest | T2, T2b, T3 to T3f | RQ1, H1 to H4 |
| 06b | `04_analysis/06b_positive_control.py` | Plants known shifts and checks the pipeline recovers them | T3g | null plan |
| 08 | `04_analysis/08_figures.py` | Figures 1 to 5 (PNG and PDF) | `05_results/figures/` | all |
| tool | `tools/freeze_plan.py` | Fingerprints the plan, settings and decision rules before the real run | `06_docs/PLAN_FREEZE.txt` | plan |
| tool | `tools/make_release.py` | SHA-256 of every output for the release | `release/SHA256SUMS.txt` | release |

Step 05 and step 07 served the KNUST survey arm, which is parked. They were removed.
All settings live in `04_analysis/settings.py`. Decision rules live in `04_analysis/stats_rules.py`.

## Table map (manuscript)

| Manuscript | File |
|---|---|
| Table 1. Baseline rebuild | `T1_replication.csv` |
| Table 2. Average effects and H1 to H4 verdicts | `T2_ate.csv`, `T2b_confirmatory.csv` |
| Figure 2. Group effects | `T3_gates.csv`, `Fig2_group_effects` |
| Table 3. Sensitivity, negative control and positive control | `T3d_sensitivity.csv`, `T3e_refuters.csv`, `T3g_positive_control.csv` |
| Supplement | `T0`, `T0b`, `T3b`, `T3c`, `T3f`, `T5a`, `Fig1`, `Fig3` to `Fig5` |

## Rules

- Never commit raw data, identifiers or keys (`.gitignore` blocks them).
- The open-data file is fetched from Zenodo by script. It is never copied into this repository.
- Never paste data or keys into any AI service. Log every AI use in `06_docs/AI_USE_LOG.md`.
- Adjust only for variables measured before Simulation 3. The survey scales are never controls.
- Freeze the plan and push the tag before setting `DATA_MODE = "real"`.
- Record code fixes in `06_docs/RUN_ERRORS.md` and plan changes in `01_audit/deviations.md`.
- Publish no table cell with fewer than 10 treated staff.

## Licences

Code: MIT (see LICENSE). Open data: CC BY 4.0, George et al.
