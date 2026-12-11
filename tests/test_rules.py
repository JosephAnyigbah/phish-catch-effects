"""Tests for parsing, scoring, sample rules and settings. Run: python -m pytest -q"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_analysis"))
import settings as S                     # noqa: E402
from common import leading_number, event, parse_timestamp, plan_fingerprint   # noqa: E402
import stats_rules as SR                 # noqa: E402

imp = importlib.import_module("02_fetch_import")


def test_leading_number_reads_likert_labels():
    assert leading_number("7. Strongly agree") == 7
    assert leading_number("1 (very low)") == 1
    assert leading_number("5 (extremly)") == 5
    assert np.isnan(leading_number(np.nan))


def test_event_codes_logs():
    s = pd.Series(["--", "24/02/2025 15:55:16", np.nan])
    out = event(s)
    assert out.iloc[0] == 0 and out.iloc[1] == 1 and np.isnan(out.iloc[2])


def test_timestamps_both_formats_and_swap():
    assert parse_timestamp("13/05/2025 10:43:29") == pd.Timestamp("2025-05-13 10:43:29")
    t = parse_timestamp("45996.5")             # Excel read 12/05/2025 as 5 Dec 2025
    assert (t.year, t.month, t.day) == (2025, 5, 12)
    assert pd.isna(parse_timestamp("--"))


def toy_raw(n=4):
    """A tiny raw table with every column the import uses."""
    raw = {"anonymisedEmail": ["a", "b", "c", "a"][:n], "Age": ["25-34"] * n, "Gender": ["Female", "Male", "Non-binary", "Female"][:n],
           "JobRole_std": ["academic", np.nan, "non-academic tech", "academic"][:n],
           "[anonymized institution]_years_groups": ["1-5"] * n, "cybsafeLinkClicked": [0] * n}
    for i in (1, 2):
        raw[f"Optimism_bias_self_{i}"] = ["2"] * n; raw[f"Optimism_bias_other_{i}"] = ["5"] * n
    for i in range(1, 5):
        raw[f"self_efficacy_{i}"] = ["6"] * n
    for i in range(1, 7):
        raw[f"risk_perception_{i}"] = ["6. Agree"] * n
    raw["risk_perception_5"] = ["1. Strongly disagree", np.nan, "4. Neither", "1. Strongly disagree"][:n]
    for i in range(1, 13):
        raw[f"locus_of_control_{i}"] = [2.0] * n
    for i in range(1, 9):
        raw[f"Acceptance _{i}"] = ["5. Somewhat agree"] * n
    raw["Acceptance _7"] = ["3. Somewhat disagree"] * n
    for i in range(1, 14):
        raw[f"negative_emotions_{i}"] = ["2 (a little)"] * n
    raw["negative_emotions_11"] = ["1 (very slightly or not at all)"] * n
    for i in range(1, 6):
        raw[f"Training intention _{i}"] = ["4. Neither"] * n
    for sim in ("sim1", "sim2"):
        for c in ("EmailLinkClicked_TimeStamp", "CredSupplied_TimeStamp_Compromised", "Phishing_Reported_On",
                  "MessageDeleted_TimeStamp"):
            raw[f"{sim}_{c}"] = ["--"] * n
        raw[f"{sim}_MessageRead_TimeStamp"] = ["01/02/2025 10:00:00"] * n
    raw["sim1_OutOfOfficeDays"] = [0] * n
    raw["sim1_EmailLinkClicked_TimeStamp"] = ["x", "--", "--", "x"][:n]
    for c in ("sim0_Viewed Landing Page_Time_c1_2023-03-29", "sim0.5_Viewed Landing Page_Time_c2_2024-07-22",
              "sim0_Data Entered_Time_c1_2023-03-29", "sim0.5_Data Entered_Time_c2_2024-07-22"):
        raw[c] = ["--", np.nan, "--", "--"][:n]
    return pd.DataFrame(raw)


def test_sample_rules_and_scoring():
    clean, flow = imp.build(toy_raw())
    assert len(clean) == 3                                 # duplicate "a" removed, first kept
    assert list(clean["rule_published"]) == [1, 0, 0]      # b never saw rp5, c failed it
    assert list(clean["rule_corrected"]) == [1, 1, 0]      # b kept: the item was not shown
    assert clean.loc[0, "lc1"] == 6                        # reversed: 8 - 2
    assert clean.loc[0, "optimism_bias"] == 3              # peer 5 - self 2
    assert clean.loc[1, "role"] == "missing" and clean.loc[1, "role_missing"] == 1
    assert clean.loc[2, "gender_other"] == 1               # kept in the causal models
    assert clean.loc[1, "history_missing"] == 1
    assert clean.loc[0, "caught3"] == 1 and clean.loc[1, "caught3"] == 0


def test_no_post_treatment_controls():
    assert not set(S.COVARIATES) & set(S.MEDIATORS + ["training_intention"])


def test_settings_are_sane():
    assert S.DATA_MODE in ("rehearsal", "real")
    assert 0 < S.PS_CLIP < 0.1 and S.N_FOLDS >= 2


def test_holm_matches_textbook():
    # p = .01, .04, .03, .005 -> ranks 4, 1, 2, 3 -> .02, .03, .06, .06 after the running maximum
    assert np.allclose(SR.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert SR.holm([0.9, 0.8])[0] == 1.0                     # capped at 1


def test_tost_and_margin_curve():
    p, lo, hi, eq = SR.tost(0.0, 0.01, 0.05)
    assert eq and p < 0.001 and np.isclose(hi, 0.01645, atol=1e-4)
    p, lo, hi, eq = SR.tost(0.02, 0.03, 0.05)                 # 90% CI -0.029 to 0.069 crosses +0.05
    assert not eq and p > 0.05
    assert np.isclose(SR.margin_curve(0.02, 0.03), 0.02 + 1.6449 * 0.03, atol=1e-3)


def test_verdict_classes():
    assert SR.verdict(0.15, 0.03, 0.001, 0.05, +1).startswith("EFFECT as hypothesised")
    assert SR.verdict(-0.15, 0.03, 0.001, 0.05, +1).startswith("EFFECT OPPOSITE")
    assert SR.verdict(0.0, 0.01, 0.9, 0.05, +1).startswith("EQUIVALENT")
    assert SR.verdict(0.02, 0.036, 0.6, 0.05, +1).startswith("INCONCLUSIVE")


def test_aggregate_reps_median_rule():
    th, se = SR.aggregate_reps([0.1, 0.2, 0.3], [0.05, 0.05, 0.05])
    assert th == 0.2 and np.isclose(se, np.sqrt(0.05 ** 2 + 0.1 ** 2))   # spread across splits widens the SE


def test_positive_control_plants_the_shift():
    rng = np.random.default_rng(1)
    n = 200_000
    d = rng.binomial(1, 0.3, n)
    y = rng.binomial(1, 0.2, n).astype(float)
    up = SR.plant_effect(y, d, 0.05, rng)
    down = SR.plant_effect(y, d, -0.05, rng)
    assert np.array_equal(up[d == 0], y[d == 0])             # untreated never touched
    assert abs((up[d == 1].mean() - y[d == 1].mean()) - 0.05) < 0.005
    assert abs((down[d == 1].mean() - y[d == 1].mean()) + 0.05) < 0.005


def test_freeze_ignores_data_mode_only():
    fp = plan_fingerprint()
    assert set(fp) == set(S.FROZEN_FILES) and all(len(v) == 64 for v in fp.values())


def test_margin_is_set_and_family_is_fixed():
    assert 0 < S.MARGIN < 0.2 and S.MARGIN in S.MARGIN_CHECKS
    assert list(S.CONFIRMATORY) == ["H1", "H2", "H3", "H4"]
