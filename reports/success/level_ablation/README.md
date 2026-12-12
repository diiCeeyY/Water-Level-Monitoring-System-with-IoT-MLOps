# 24-hour forecast studies

**Decision: retain the incumbent.** Adding the current level had little effect in the matched comparison. Adjusting the forecast average over 72 hours reduced the number of weeks outside the bias limit but increased MAE in every one of six evaluation runs.

## 1. Does the current grid reading help?

The model file matches the hash in the earlier relay study. Its 51 features include recent lags and rolling statistics. The current level also enters some derived features indirectly. The paired refits differ only by adding the current grid level explicitly. Both used the cached historical consumption profile. The comparison with the incumbent also changes training data and training settings, so only the paired difference isolates the extra feature.

| October 2031 evaluation | MAE (pp) | Bias (pp) | Low-level MAE (pp) | Weeks within +/-3 pp |
|---|---:|---:|---:|---:|
| Persistence / seasonal naive | 23.22 | -0.06 | 21.54 | 18/18 |
| Incumbent | 13.12 | +0.31 | 10.02 | 14/18 |
| Matched refit, 51 inputs | 11.66 | +1.07 | 8.19 | 13/18 |
| Matched refit, 52 inputs | 11.64 | +1.02 | 8.18 | 13/18 |

The extra feature lowered overall MAE by 0.018 pp relative to the paired refit. Four runs improved and two worsened. The 52-input model beat the naive and incumbent MAE in 18 and 16 weeks respectively. Low-level MAE was no worse in 12 weeks. Only **8/18** weeks passed all four gates. Its largest absolute weekly bias reached 4.25 pp.

The 10 training seeds supplied 20,160 issue times. Separate four-seed selection and calibration windows chose 15 leaves and pure absolute-error loss. Calibration compared mixtures of L1 and L2 LightGBM predictions. Both arms used the same weight. No persistence term entered either challenger. The archived boosters include both loss functions.

## 2. Can a rolling adjustment stabilize bias?

The first study motivated a separate experiment. The new rule subtracts a fraction of the difference between the average of previously issued forecasts and the mean training target (64.54%). January 2032 calibration chose the full difference over the preceding 72 hours. Each sequence has its own forecast history. The current prediction and future observations are excluded from the rolling mean. This tests an assumption of stationary average tank level that may fail during sustained operating changes.

| April 2032 evaluation | MAE (pp) | Bias (pp) | Low-level MAE (pp) | Weeks within +/-3 pp |
|---|---:|---:|---:|---:|
| Persistence / seasonal naive | 22.96 | -0.42 | 20.54 | 17/18 |
| Incumbent | 12.63 | -0.89 | 8.53 | 11/18 |
| Frozen 52-input model | 11.76 | -0.04 | 8.03 | 15/18 |
| Same model with adjustment | 12.17 | -0.17 | 9.26 | 16/18 |

The adjustment lowered worst absolute weekly bias from 6.86 to 4.53 pp. It increased MAE by 0.19 to 0.73 pp per run. Only **4/18** weeks passed all gates. The simpler 52-input version remains a research comparator. No learned model satisfied the weekly bias requirement throughout either evaluation.

## Scope and evidence

Each evaluation used six fresh event-free simulations with three consecutive weeks per seed and 12,096 paired origins. The 15-minute origins overlap. The 18 weeks per experiment are clustered in six runs. Low-level rows have issue level below 40% (1,142 and 858 rows respectively). Every observed target matched the grid exactly 24 hours later. Signed error is prediction minus observation. Persistence and the 24-hour seasonal naive give identical predictions at this horizon.

The frozen gates require absolute bias at most 3 pp, lower MAE than both the naive and incumbent, and low-level MAE no worse than the incumbent in every week. Pooled bias can hide week-to-week failures. These synthetic experiments do not explain the earlier sealed bias or establish performance during outages. No consumption shifts, sealed evaluations, Telegram delivery or registry changes were part of either study.

See the [model selection](selection.json), [calibration protocol](protocol.json), [first evaluation](evaluation.json), [second protocol](center/protocol.json), [second evaluation](center/evaluation.json) and [paired audit](audit.json). Each evaluation directory includes a compressed CSV of predictions.

## Reproduction

After extracting the archive, run the following command from its root with Python 3.11 or later. It verifies checksums, timing, pooled and weekly errors and gate decisions using the standard library.

```powershell
python scripts/verify_forecast_archive.py
```

The full model audit below also checks the source and cached model hashes and the paired booster feature lists. It requires the installed project and original local 24-hour bundle. Regeneration overwrites local study artifacts, so use a separate checkout.

```powershell
python scripts/audit_level_study.py
$cache = "$env:TEMP/wlm-level-study"
python scripts/prepare_level_study.py fit --cache $cache
foreach ($stage in "selection","calibration","evaluation") {
    python scripts/prepare_level_study.py $stage --cache $cache
    python scripts/study_level_ablation.py $stage --cache $cache
}
python scripts/check_forecast_center.py calibration --cache $cache
python scripts/check_forecast_center.py evaluation --cache $cache
python scripts/audit_level_study.py
```
