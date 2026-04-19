# Ex_yu — Iberia Retail Energy Consumption Forecasting

**Team:** ex_yu | **Competition:** Axpo Datathon 2026

## Overview
Predicts aggregated 15-minute energy consumption across all retail clients in Iberia for 2026.
Evaluated on MAE of portfolio-level 15-min totals.

## Repository Structure

```
code/
  notebooks/
    03_build_v2_features.py   — PySpark feature engineering pipeline
    04_backtest.py            — Walk-forward backtest (Lasso, feature selection)
    05_train_final.py         — Final model training + MLflow registration
    submission.ipynb          — Databricks submission notebook
  src/
    builders.py               — Feature builder utilities
    calendar.py               — Calendar / holiday feature helpers
    store.py                  — Feature store helpers

Presentation/
  iberia_forecasting_final.pdf
```

## Approach

1. **Feature Engineering** — 82 features built in PySpark: lag values (1d–28d), rolling stats, calendar/DST/daylight, exogenous forecasts (demand, PV, wind), cyclical encodings, weather wind interactions.
2. **Feature Selection** — F-statistic + Mutual Information combined score, correlation pruning (threshold 0.85), top 15 retained.
3. **Model** — Lasso (RMSE loss, L1 regularization). Alpha tuned by val RMSE on parallel grid search. Trained on Jan–Nov 2025.
4. **Validation** — 8-fold walk-forward cross-validation with train/val RMSE gap tracking.
