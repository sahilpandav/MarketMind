# Does recent BTCUSDT quote history help predict the next second?

On two validation dates, adding five earlier observations to the current
snapshot raised pooled macro-F1 from **0.363527 to 0.374217**. History
improved on the snapshot on both dates, but lost to the two constant rules
on September 1. Most of the improvement came from identifying unchanged
mid-prices. The one-time test comparison remains reserved for phase 17.

## Validation results

Each cell gives **macro-F1 / accuracy**. The last row compares macro-F1
on identical timestamps. The pooled column combines all predictions before
computing the metrics. It gives each example equal weight.

| Method | 2024-09-01 UTC | 2024-10-01 UTC | Pooled |
| --- | ---: | ---: | ---: |
| Eligible seconds | 85,867 | 86,239 | 172,106 |
| Always unchanged | 0.284002 / 74.22% | 0.266247 / 66.49% | 0.275307 / 70.35% |
| Training majority | 0.284002 / 74.22% | 0.266247 / 66.49% | 0.275307 / 70.35% |
| Snapshot | 0.268563 / 25.26% | 0.451761 / 45.15% | 0.363527 / 35.23% |
| History | 0.272355 / 25.63% | 0.468272 / 47.10% | 0.374217 / 36.39% |
| History minus snapshot | +0.003792 | +0.016511 | **+0.010690** |

The training majority was UNCHANGED, so the two rules made identical
predictions. Their 70.35% pooled accuracy reflects the frequency of that
class. They missed all 51,036 moves. History caught about 80% of each
direction, but called a move on 99,391 of 121,070 unchanged seconds.
Its recall for UNCHANGED was only 4.09% on September 1 and 33.26% on
October 1. These are individual dates, not monthly estimates.

## Where predictions changed

| Correct method at the same second | September 1 | October 1 | Pooled |
| --- | ---: | ---: | ---: |
| Both models | 21,015 | 37,518 | 58,533 |
| Snapshot alone | 676 | 1,416 | 2,092 |
| History alone | 990 | 3,102 | 4,092 |
| Neither model | 63,186 | 44,203 | 107,389 |

History got 2,000 more labels right overall. Correct UNCHANGED calls rose
by 2,001, correct UP calls rose by 17 and correct DOWN calls fell by 18.
Both directional F1 scores rose slightly because the model made fewer
false calls. Adjacent windows overlap, and performance varied substantially
across the two dates. These observations establish neither statistical
significance nor trading profitability.

### Pooled errors by actual class

The three prediction columns form a confusion matrix for each method.
Each row also reports the metrics for the named class. The constant row
group applies to each rule separately.

| Method | Actual class | Count | Pred. unchanged | Pred. up | Pred. down | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | UNCHANGED | 121,070 | 121,070 | 0 | 0 | 0.7035 | 1.0000 | 0.8259 |
| Constant | UP | 25,514 | 25,514 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Constant | DOWN | 25,522 | 25,522 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Snapshot | UNCHANGED | 121,070 | 19,678 | 49,790 | 51,602 | 0.8733 | 0.1625 | 0.2741 |
| Snapshot | UP | 25,514 | 1,413 | 20,467 | 3,634 | 0.2771 | 0.8022 | 0.4119 |
| Snapshot | DOWN | 25,522 | 1,441 | 3,601 | 20,480 | 0.2705 | 0.8024 | 0.4046 |
| History | UNCHANGED | 121,070 | 21,679 | 48,717 | 50,674 | 0.8814 | 0.1791 | 0.2977 |
| History | UP | 25,514 | 1,440 | 20,484 | 3,590 | 0.2814 | 0.8029 | 0.4168 |
| History | DOWN | 25,522 | 1,476 | 3,584 | 20,462 | 0.2738 | 0.8017 | 0.4082 |

## Frozen pilot specification

- **Sample.** Use Binance Spot BTCUSDT best quotes on the first UTC day of
  each month in 2024. Train on January through August (686,397 examples),
  validate on September and October, and reserve November and December.
- **Eligibility.** At each whole second use the latest valid quote already
  received, at most one second old. Require seven consecutive observations
  from t − 5 through t + 1 within one date and segment. Compare exact decimal
  bid plus ask at t + 1 and t for the label. Only inputs through t are visible.
- **Inputs.** The snapshot uses spread (USDT per BTC), total displayed
  quantity (BTC) and bid minus ask quantity divided by total quantity.
  History uses six such triples in chronological order, then the five
  earlier mid-prices minus the current midpoint (USDT per BTC).
- **Fits.** Retain the two constant rules and both multinomial logistic
  regressions. Standardize with training means and population standard
  deviations, mapping constant columns to zero. Weight each training
  example by the training size divided by three times its class count.
  Use L2, C = 1, lbfgs, tolerance 0.0001 and at most 1,000 iterations.
  Both fits converged, in 22 and 69 iterations respectively. Keep the
  original fitted parameters and scaling fixed.
- **Decisions.** Choose the highest class score. Break ties, including
  training majority ties, in UNCHANGED, UP, DOWN order. Use no additional
  thresholds. Score all four methods on identical rows without class weights.
- **Comparison.** Average the three class F1 scores equally. For each
  class, F1 is twice the number of correct calls divided by the sum of
  actual and predicted counts. Set undefined ratios to zero. Report pooled
  history minus snapshot macro-F1 as the primary difference, with daily
  differences, accuracy and class errors alongside it.

## Reproducing the validation report

With the local example archives and fitted `artifacts/baselines/models.json`
from [baseline training](fit_baselines.py), run `python validate_baselines.py`.
The [validation script](validate_baselines.py) reads the two validation
archives and writes `artifacts/baselines/validation.json` locally. The report
includes the model file digest, daily and pooled confusion matrices, class
counts, precision, recall, F1 and paired counts. The script never refits.
