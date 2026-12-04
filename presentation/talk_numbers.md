# Numbers used in the talk

Held-out test set, one-hour-ahead NIMAP forecast. Regenerate with `uv run python run_all.py`.

## Measured and filled NIMAP values in the wide table

| NIMAP value at a patient time point | Count |
|---|---|
| Real sensor readings (flag = 1) | 194,635 |
| Filled between two readings (flag = 0) | 69,180 |
| Filled after the last reading, carried forward (flag = 0) | 92,988 |
| Empty: before the first reading, or no reading at all | 110,038 |
| Patient time points in total | 466,841 |

The models read only the real sensor readings.

## Onset: at or above 65 mmHg now, below it an hour later

| Model | Onset events | Warned (forecast < 65) | Share warned | Mean forecast change (mmHg) | Mean actual change (mmHg) |
|---|---|---|---|---|---|
| LOCF (trivial baseline) | 1,332 | 0 | 0.0% | +0.0 | -13.1 |
| XGBoost | 1,332 | 66 | 5.0% | -1.2 | -13.1 |
| GRU-D | 1,332 | 153 | 11.5% | -2.6 | -13.1 |
| Neural ODE (plain) | 1,332 | 122 | 9.2% | -1.7 | -13.1 |
| Neural ODE (stability-aware) | 1,332 | 98 | 7.4% | -1.5 | -13.1 |

## Forecast error (MAE, mmHg) by how far the pressure actually moved

| Model | Actual change under 5 mmHg (8,193 pairs) | Actual change 5 to 15 mmHg (7,423 pairs) | Actual change 15 mmHg or more (2,497 pairs) |
|---|---|---|---|
| LOCF (trivial baseline) | 2.17 | 8.61 | 22.63 |
| XGBoost | 3.40 | 6.98 | 16.22 |
| GRU-D | 3.33 | 6.92 | 16.50 |
| Neural ODE (plain) | 3.66 | 6.75 | 15.90 |
| Neural ODE (stability-aware) | 3.64 | 6.80 | 16.12 |

## How certain the forecast-error numbers are

| Model | MAE, 95% interval (mmHg) | Gain over LOCF, 95% interval (mmHg) | MAE minus plain Neural ODE, 95% interval (mmHg) |
|---|---|---|---|
| LOCF (trivial baseline) | 7.42 to 7.84 | - | 0.93 to 1.10 |
| XGBoost | 6.47 to 6.80 | 0.91 to 1.07 | -0.01 to 0.05 |
| GRU-D | 6.45 to 6.79 | 0.93 to 1.09 | -0.03 to 0.03 |
| Neural ODE (plain) | 6.46 to 6.78 | 0.93 to 1.10 | - |
| Neural ODE (stability-aware) | 6.50 to 6.82 | 0.89 to 1.06 | 0.02 to 0.06 |

2,000 resamples of the 906 test patients, seed 42. The intervals cover the choice of test patients only; each model was trained once, with one seed.

## Failure case

Test patient 146767, picked by hand. At hour 23.4 the reading is 80 mmHg and the Neural ODE (stability-aware) forecasts 82 mmHg for an hour later. The reading an hour later is 59 mmHg, and the next 11 readings over six hours average 61 mmHg. Forecasts of the other models for the same hour: LOCF (trivial baseline) 80, XGBoost 83, GRU-D 82, Neural ODE (plain) 82. Figure: `figures/failure_case.png`.
