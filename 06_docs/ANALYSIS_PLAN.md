# Analysis plan (frozen before any adjusted model on the real data)

Study: who is helped or harmed by being caught in a phishing simulation.
Group 10: Nahimatu Ayippey, Joseph Edem Anyigbah, Grace Badu Gyimah. Supervisor: Dr Eric Opoku Osei.

This is a secondary analysis of open data. No new data are collected. The plan is frozen by
`tools/freeze_plan.py` and the git tag `analysis-plan-v1`, pushed to the public repository before
any adjusted model runs on the real data. In the paper, call it "an analysis plan fixed and
time-stamped before estimation", never "preregistered".

## Disclosure (what was seen before the freeze)

- During planning, the supervisor's team saw unadjusted Simulation 4 reporting rates by Simulation 3 status.
- The group downloaded the open data, checked its md5 and confirmed the sample counts
  (N = 986 under the published rule, N = 1,269 under the corrected rule).
- No adjusted model and no group effect was run on the real data before the freeze.

## Data

Open data of George et al. (Zenodo v4, md5 3cb0e6f97e5cfac0906e0c3cd29029d5), CC BY 4.0.
Corrected attention rule (N = 1,269) for the effects. Published rule (N = 986) for the baseline rebuild.
Claims are made for this one university only.

## Primary objective and hypotheses

Estimate the effect of being caught in Simulation 3 on clicking, compromise and reporting in
Simulation 4, and how it differs across pre-set staff groups.

- H1: being caught raises Simulation 4 clicking (average effect above 0).
- H2: being caught lowers Simulation 4 reporting (average effect below 0).
- H3: the click effect is larger for staff who clicked in Simulations 1 or 2 than for staff who did not.
- H4: among Simulation 3 clickers, seeing the training page lowers Simulation 4 clicking.

Compromise in Simulation 4 is a supporting outcome.

## Analysis

DoubleML interactive regression model, 5 folds x 10 repeats, propensity clipped at 0.02, logistic
learners (primary) and gradient boosting (check). Covariates: `settings.COVARIATES` only, all measured
before Simulation 3. Group effects (GATES) for role, age band and prior clicking. H3 is the
prior-click minus no-prior-click group contrast, combined over the 10 split repeats by the median rule.
Sensitivity bounds (cf_y = cf_d = 0.03), E-value, Simulation 2 clicking as a negative-control outcome,
DoWhy placebo and random-common-cause refuters. Causal forest as exploratory only.
Baseline path model rebuilt first (FIML, robust SEs) and compared with the paper's Table 5.

## Test family and inference

- Confirmatory family: H1, H2, H3 and H4. Two-sided tests, Holm-adjusted together, alpha 0.05.
- Everything else (compromise, boosting learner, single group effects, refuters, forest) is supporting.
- The replicate unit is the staff member. Effects are risk differences with 95% CIs.
- Group cells with fewer than 10 treated staff are merged before reporting.

## Null plan

- Smallest effect of interest (margin): 0.05 risk difference. Anchor: the security office's decision
  unit, 5 more or fewer of every 100 caught staff. It is fixed here before any adjusted model.
- Equivalence: two one-sided tests, 90% CI inside -0.05 to +0.05.
- Margin curve: the smallest margin at which equivalence would hold is reported for every hypothesis.
  Verdicts are also shown at 0.025 and 0.10.
- Positive control: shifts of 0.05 and 0.10 are planted into the treated group's Simulation 4 outcome
  (click up, report down). The pipeline must recover them. Power at the margin is reported.
- Expected precision (DERIVED from the proposal's minimum detectable effect of about 10 points):
  SE about 0.036, so a 90% CI half-width about 0.059. Equivalence at 0.05 is unlikely. A null is then
  reported as INCONCLUSIVE with its interval.

## Pre-committed outcome table

| Result for H1 to H4 | What the paper claims |
|---|---|
| Holm p < .05, effect in the hypothesised direction | Being caught changed next-simulation behaviour by [effect] per 100 caught staff [CI] |
| Holm p < .05, effect opposite to the hypothesis | Being caught moved behaviour the other way, by [effect] [CI] |
| 90% CI inside +-0.05 | No effect larger than 5 per 100 caught staff |
| Otherwise | Inconclusive: the effect lies between [low] and [high]. Never "no effect" |

Every row is publishable. The title "Who is helped or harmed by being caught?" fits every row.

## Forbidden after results

New seeds or splits to move a verdict, a changed margin, metric, test or family, dropped groups or
outcomes, re-tuned learners, subgroups searched after the fact and reported as planned.
Exploratory work is labelled EXPLORATORY and never used for the headline.

## Deviations

Record every change after the freeze in `01_audit/deviations.md`, with the date and the reason.
