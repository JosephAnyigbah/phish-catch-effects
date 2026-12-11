"""Step 06b: positive control. Can this pipeline see an effect the size of the margin?
Run:     python 04_analysis/06b_positive_control.py
Output:  05_results/tables/T3g_positive_control.csv
How:     a known shift (1 and 2 times the margin) is planted into the Sim 4 outcome of staff caught
         in Sim 3. Untreated staff are never touched. The same model, folds and seed then estimate
         the effect again. The recovered shift should be close to the planted shift.
Why:     a null verdict is believable only if the pipeline can detect an effect of the size that
         matters. If it cannot, a null is reported as INCONCLUSIVE, never as "no effect".
The planted outcomes exist only in memory. They are never saved and never reported as findings.
"""
import warnings

import numpy as np
import pandas as pd
import doubleml as dml
from doubleml.utils import PSProcessorConfig
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import settings as S
import stats_rules as SR
from common import banner, done, load_staff, require_frozen_plan, save_table

warnings.filterwarnings("ignore")
DEMO = S.DATA_MODE == "rehearsal"
REPS = S.N_REPEATS_DEMO if DEMO else S.N_REPEATS


def ate(df, y):
    np.random.seed(S.SEED)                     # same sample splits for the original and planted runs
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    data = dml.DoubleMLData(df, y_col=y, d_cols=S.TREATMENT, x_cols=S.COVARIATES)
    m = dml.DoubleMLIRM(data, ml_g=lr(), ml_m=lr(), n_folds=S.N_FOLDS, n_rep=REPS,
                        ps_processor_config=PSProcessorConfig(clipping_threshold=S.PS_CLIP))
    m.fit()
    return float(m.coef[0]), float(m.se[0])


banner("Step 06b", "positive control", ["T3g_positive_control"])
require_frozen_plan()
d = load_staff()
s = d[d[f"rule_{S.SAMPLE_RULE_CAUSAL}"] == 1].dropna(subset=[S.TREATMENT] + S.OUTCOMES).reset_index(drop=True)
rng = np.random.default_rng(S.SEED)
rows = []
for y, sign in [("click4", +1), ("report4", -1)]:       # plant in the direction each hypothesis predicts
    base_theta, base_se = ate(s, y)
    for k in S.PLANT_MULTIPLES:
        shift = sign * k * S.MARGIN
        p = s.copy()
        p[y] = SR.plant_effect(s[y], s[S.TREATMENT], shift, rng)
        theta, se = ate(p, y)
        lo, hi = theta - SR.Z95 * se, theta + SR.Z95 * se
        target = base_theta + shift
        rows.append({"outcome": y, "planted_shift": round(shift, 3), "unplanted_effect_same_splits": round(base_theta, 4),
                     "planted_run_effect": round(theta, 4), "recovered_shift": round(theta - base_theta, 4),
                     "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                     "ci_covers_original_plus_shift": "yes" if lo <= target <= hi else "NO",
                     "power_to_detect_shift": round(SR.power_at(shift, se), 2)})
t = pd.DataFrame(rows)
print(t.to_string(index=False))
print("\nRead it this way. unplanted_effect_same_splits can differ a little from T2 because the splits are re-drawn\n"
      "here with one seed. recovered_shift should sit near planted_shift. power_to_detect_shift is the chance\n"
      "of detecting an effect that size with this sample. Below 0.80 at 1 x margin means a null on that\n"
      "outcome is reported as INCONCLUSIVE with its interval, never as 'no effect'.")
save_table(t, "T3g_positive_control")
done("python 04_analysis/08_figures.py")
