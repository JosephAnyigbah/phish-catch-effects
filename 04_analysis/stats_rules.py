"""Decision rules for the confirmatory tests, kept in one place and unit-tested.

- holm():        Holm step-down adjustment for one test family (Holm, 1979).
- tost():        two one-sided tests on a normal estimate (Schuirmann, 1987; Lakens, 2017).
                 Equivalence holds when the 90% CI lies inside -margin to +margin.
- margin_curve(): the smallest margin at which equivalence would hold.
- aggregate_reps(): combines repeated sample splits by the median rule used by DoubleML.
- verdict():     the pre-committed outcome class for one confirmatory estimate.
- plant_effect(): adds a known effect to a binary outcome for the positive control.

The margin and the test family are fixed in settings.py and frozen before the real run.
"""
import numpy as np
from scipy.stats import norm

Z90 = norm.ppf(0.95)       # 1.645: the 90% CI used by TOST at alpha .05
Z95 = norm.ppf(0.975)      # 1.960


def holm(pvals):
    """Holm-adjusted p-values, in the input order. Adjusted values never exceed 1."""
    p = np.asarray(pvals, dtype=float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (k - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def tost(theta, se, margin):
    """Returns (p_tost, ci90_low, ci90_high, equivalent) for H0: |effect| >= margin."""
    p_low = 1 - norm.cdf((theta + margin) / se)     # H0: effect <= -margin
    p_high = norm.cdf((theta - margin) / se)        # H0: effect >= +margin
    lo, hi = theta - Z90 * se, theta + Z90 * se
    return max(p_low, p_high), lo, hi, bool(lo > -margin and hi < margin)


def margin_curve(theta, se):
    """Smallest margin at which the 90% CI sits inside +-margin."""
    return max(abs(theta - Z90 * se), abs(theta + Z90 * se))


def aggregate_reps(thetas, ses):
    """Median aggregation over repeated sample splits (Chernozhukov et al., 2018)."""
    t = np.asarray(thetas, dtype=float)
    s = np.asarray(ses, dtype=float)
    theta = float(np.median(t))
    se = float(np.median(np.sqrt(s ** 2 + (t - theta) ** 2)))
    return theta, se


def verdict(theta, se, p_holm, margin, expected_sign, alpha=0.05):
    """Pre-committed outcome class (see 06_docs/ANALYSIS_PLAN.md, outcome table).

    expected_sign: +1 if the hypothesis predicts an increase, -1 for a decrease.
    """
    _, lo90, hi90, equiv = tost(theta, se, margin)
    lo95, hi95 = theta - Z95 * se, theta + Z95 * se
    if p_holm < alpha:
        side = "as hypothesised" if np.sign(theta) == expected_sign else "OPPOSITE to the hypothesis"
        if equiv:
            return f"REAL BUT SMALL: effect {side}, and inside +-{margin:g}"
        return f"EFFECT {side}"
    if equiv:
        return f"EQUIVALENT: no effect larger than +-{margin:g}"
    return f"INCONCLUSIVE: the effect lies between {lo95:.3f} and {hi95:.3f}"


def plant_effect(y, d, shift, rng):
    """Positive control. Moves the treated group's outcome rate by `shift` in expectation.

    shift > 0: flips some treated 0s to 1. shift < 0: flips some treated 1s to 0.
    Untreated rows are never touched, so the true effect moves by `shift`.
    """
    y = np.asarray(y, dtype=float).copy()
    d = np.asarray(d).astype(bool)
    base = y[d].mean()
    if shift == 0:
        return y
    q = shift / (1 - base) if shift > 0 else -shift / base
    if not 0 <= q <= 1:
        raise ValueError(f"Cannot plant a shift of {shift} on a treated rate of {base:.3f}.")
    u = rng.random(len(y))
    if shift > 0:
        y[d & (y == 0) & (u < q)] = 1
    else:
        y[d & (y == 1) & (u < q)] = 0
    return y


def power_at(margin, se, alpha=0.05):
    """Approximate two-sided power to detect an effect the size of the margin, given the SE seen."""
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(abs(margin) / se - z) + norm.cdf(-abs(margin) / se - z))
