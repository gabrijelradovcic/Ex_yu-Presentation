# Databricks notebook — CatBoost Walk-Forward Backtester
# Feature selection: F-statistic + Mutual Information + Correlation pruning
# Hyperparameter tuning: Optuna on representative fold
# Train vs val MAE gap reported per fold to diagnose overfitting

# COMMAND ----------
# %pip install scikit-learn mlflow --quiet

# COMMAND ----------
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import mlflow
from joblib import Parallel, delayed

from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from pyspark.sql import functions as F

# ── Config ────────────────────────────────────────────────────────────────────
FEATURE_TABLE       = "datathon.ex_yu.features__aggregate_v2"
BACKTEST_EXPERIMENT = "/Workspace/datathon/ex_yu/backtesting"
TRAIN_START         = pd.Timestamp("2025-01-01")

# Fold used for feature selection and hyperparameter tuning (needs ≥6 months data)
TUNING_FOLD_TRAIN_END = "2025-09-01"   # 8-month training window
TUNING_FOLD_VAL_START = "2025-09-01"
TUNING_FOLD_VAL_END   = "2025-10-01"
OPTUNA_TRIALS         = 30             # trials for CatBoost tuning
N_FEATURES_SELECT     = 15            # keep top N after selection + corr pruning (was 30)
CORR_THRESHOLD        = 0.85          # more aggressive corr pruning (was 0.90)
ES_FRACTION           = 0.15
BLEND_ALPHA           = 0.10          # lag_7d fallback weight in final prediction

# Walk-forward folds
FOLDS = [
    ("fold_01_3m",  "2025-04-01", "2025-04-01", "2025-05-01"),
    ("fold_02_4m",  "2025-05-01", "2025-05-01", "2025-06-01"),
    ("fold_03_5m",  "2025-06-01", "2025-06-01", "2025-07-01"),
    ("fold_04_6m",  "2025-07-01", "2025-07-01", "2025-08-01"),
    ("fold_05_7m",  "2025-08-01", "2025-08-01", "2025-09-01"),
    ("fold_06_8m",  "2025-09-01", "2025-09-01", "2025-10-01"),
    ("fold_07_9m",  "2025-10-01", "2025-10-01", "2025-11-01"),
    ("fold_08_10m", "2025-10-01", "2025-10-01", "2025-12-01"),
]

FEATURE_COLS = [
    "lag_1d_kw", "lag_2d_kw", "lag_7d_kw", "lag_14d_kw", "lag_21d_kw", "lag_28d_kw",
    "lag_mean_4w_kw", "kw_trend_7_28",
    "kw_per_client_7d", "lag_ratio_7_mean", "lag_ratio_2_7", "lag_ratio_1_7", "lag_ratio_28_mean",
    "portfolio_share_7d", "portfolio_share_28d", "portfolio_share_mean",
    "lag_7d_client_count", "lag_28d_client_count", "client_count_trend_7_28",
    "rolling_24h_kw", "rolling_7d_kw", "hist_slot_mean_kw",
    "demand_forecast", "pv_forecast", "wind_forecast",
    "demand_forecast_pct_change", "pv_forecast_pct_change", "wind_forecast_pct_change",
    "hour", "quarter_hour", "quarter_hour_of_day", "quarter_hour_of_week",
    "slot_index_of_day", "day_of_week", "day_of_month", "day_type",
    "month", "week_of_year", "day_of_year",
    "is_weekend", "is_holiday", "is_bridge_day", "is_special_event_day",
    "is_pre_holiday", "is_post_holiday",
    "days_since_holiday", "days_until_holiday",
    "is_hot_season", "daylight_excess_min",
    "doy_sin_1", "doy_cos_1", "doy_sin_2", "doy_cos_2",
    "is_dst", "utc_offset_hours", "is_dst_transition_day",
    "day_has_23h", "day_has_25h", "daylight_minutes",
    "minutes_from_sunrise", "minutes_from_sunset",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "minute_sin", "minute_cos", "dom_sin", "dom_cos",
    "weather_wind_u_100m", "weather_wind_v_100m", "weather_wind_speed_100m",
    "weather_wind_dir_sin", "weather_wind_dir_cos",
    "weather_cold_wind", "weather_warm_wind",
    "weather_wind_season_effect", "weather_cold_wind_heating", "weather_warm_wind_cooling",
    "weather_wind_power",
]

CATEGORICAL_COLS = [
    "hour", "quarter_hour", "quarter_hour_of_day", "quarter_hour_of_week",
    "day_of_week", "day_type", "month", "week_of_year",
    "is_weekend", "is_holiday", "is_bridge_day", "is_special_event_day",
    "is_pre_holiday", "is_post_holiday", "is_dst",
    "is_dst_transition_day", "day_has_23h", "day_has_25h", "is_hot_season",
]

# COMMAND ----------
# ── Load feature table ────────────────────────────────────────────────────────

feature_sdf = spark.table(FEATURE_TABLE)
frame_pdf   = feature_sdf.orderBy("datetime_15min").toPandas()
frame_pdf["datetime_15min"] = pd.to_datetime(frame_pdf["datetime_15min"])
frame_pdf   = frame_pdf.sort_values("datetime_15min").reset_index(drop=True)

avail_features  = [c for c in FEATURE_COLS if c in frame_pdf.columns]
missing_features = [c for c in FEATURE_COLS if c not in frame_pdf.columns]

print(f"Rows        : {len(frame_pdf):,}")
print(f"Range       : {frame_pdf['datetime_15min'].min()} → {frame_pdf['datetime_15min'].max()}")
print(f"Features    : {len(avail_features)} / {len(FEATURE_COLS)}")
if missing_features:
    print(f"Missing     : {missing_features}")

# COMMAND ----------
# ── Metric helpers ────────────────────────────────────────────────────────────

def mae(y, yhat):  return float(np.abs(y - yhat).mean())
def rmse(y, yhat): return float(np.sqrt(((y - yhat)**2).mean()))
def mape(y, yhat):
    m = y > 0
    return float(np.abs((y[m] - yhat[m]) / y[m]).mean() * 100) if m.sum() else float("nan")
def bias(y, yhat): return float((yhat - y).mean())


def split_fold(train_end, val_start, val_end):
    tm = (frame_pdf["datetime_15min"] >= TRAIN_START) & (frame_pdf["datetime_15min"] < pd.Timestamp(train_end))
    vm = (frame_pdf["datetime_15min"] >= pd.Timestamp(val_start)) & (frame_pdf["datetime_15min"] < pd.Timestamp(val_end))
    return frame_pdf[tm].copy(), frame_pdf[vm].copy()


def es_split(train_pdf):
    n = max(96, min(int(len(train_pdf) * ES_FRACTION), len(train_pdf) - 96))
    return train_pdf.iloc[:-n], train_pdf.iloc[-n:]


def prepare_X(pdf, feats, cat_as_category=True):
    X = pdf[feats].copy()
    if cat_as_category:
        for c in CATEGORICAL_COLS:
            if c in X.columns:
                X[c] = X[c].astype("category")
    return X


def blend(yhat_model, lag7_fallback, alpha=BLEND_ALPHA):
    return (1.0 - alpha) * np.asarray(yhat_model, dtype=np.float64) + alpha * lag7_fallback

# COMMAND ----------
# ── Phase 1a: Feature Selection ───────────────────────────────────────────────
# Run on the tuning fold training window (8 months) — enough data for stable estimates.

print(f"Running feature selection on [{TRAIN_START.date()}, {TUNING_FOLD_TRAIN_END})")
fs_train, fs_val = split_fold(TUNING_FOLD_TRAIN_END, TUNING_FOLD_VAL_START, TUNING_FOLD_VAL_END)

# Use all numeric values; fill nulls with column median for scoring
X_fs_raw = fs_train[avail_features].copy()
for c in CATEGORICAL_COLS:
    if c in X_fs_raw.columns:
        X_fs_raw[c] = X_fs_raw[c].astype(float)
X_fs = X_fs_raw.fillna(X_fs_raw.median())
y_fs = fs_train["active_kw"].values


def normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-12)


print("  Computing F-statistic scores...")
f_vals, f_pvals = f_regression(X_fs, y_fs)
f_vals = np.nan_to_num(f_vals, nan=0.0)

print("  Computing mutual information scores...")
mi_vals = mutual_info_regression(X_fs, y_fs, random_state=7)

# Combined score: 60% F-stat + 40% MI
combined = 0.6 * normalise(f_vals) + 0.4 * normalise(mi_vals)

scores_df = pd.DataFrame({
    "feature": avail_features,
    "f_score": f_vals,
    "f_pval":  f_pvals,
    "mi_score": mi_vals,
    "combined": combined,
}).sort_values("combined", ascending=False).reset_index(drop=True)

print(f"\nTop 15 features by combined score:")
print(scores_df[["feature", "f_score", "mi_score", "combined"]].head(15).to_string(index=False))

# Correlation pruning: drop redundant features with |r| > CORR_THRESHOLD
top_ordered = scores_df["feature"].tolist()
corr_mat    = X_fs[top_ordered].corr().abs()
to_drop     = set()
for i, fi in enumerate(top_ordered):
    if fi in to_drop:
        continue
    for j, fj in enumerate(top_ordered):
        if j <= i or fj in to_drop:
            continue
        if corr_mat.loc[fi, fj] > CORR_THRESHOLD:
            to_drop.add(fj)  # keep higher-ranked (lower index)

SELECTED_FEATURES = [f for f in top_ordered if f not in to_drop][:N_FEATURES_SELECT]
print(f"\nDropped {len(to_drop)} correlated features. Selected {len(SELECTED_FEATURES)} features.")
print(f"Dropped: {sorted(to_drop)}")

# COMMAND ----------
# ── Phase 2: Tune Lasso alpha (RMSE loss, parallel grid search) ───────────────

fs_fit, fs_es = es_split(fs_train)
X_fit = prepare_X(fs_fit, SELECTED_FEATURES, cat_as_category=False).fillna(0)
y_fit = fs_fit["active_kw"].values
X_val = prepare_X(fs_val, SELECTED_FEATURES, cat_as_category=False).fillna(0)
y_val = fs_val["active_kw"].values

print(f"\nTuning on {len(fs_fit):,} fit rows → val {len(fs_val):,} rows")

ALPHAS = np.logspace(0, 6, 50)

def _eval_lasso(a):
    m = Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=a, max_iter=10000, random_state=7))])
    m.fit(X_fit, y_fit)
    pred = m.predict(X_val)
    return a, rmse(y_val, pred), mae(y_val, pred)

print("Tuning Lasso (RMSE loss, L1 reg) [parallel]...")
lasso_res = Parallel(n_jobs=-1)(delayed(_eval_lasso)(a) for a in ALPHAS)
BEST_ALPHA, best_val_rmse, best_val_mae_tune = min(lasso_res, key=lambda x: x[1])
print(f"  Best val RMSE: {best_val_rmse:.2f}  MAE: {best_val_mae_tune:.2f}  alpha: {BEST_ALPHA:.4f}")
print(f"\nTuning complete.  alpha={BEST_ALPHA:.4f}")

# COMMAND ----------
# ── Phase 3: Walk-Forward Backtest — CatBoost + train/val gap ─────────────────

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(BACKTEST_EXPERIMENT)

results = []

with mlflow.start_run(run_name="backtest__lasso") as parent_run:
    mlflow.set_tags({
        "n_folds": str(len(FOLDS)),
        "n_features_selected": str(len(SELECTED_FEATURES)),
        "n_features_dropped_corr": str(len(to_drop)),
        "blend_alpha": str(BLEND_ALPHA),
    })
    mlflow.log_params({"lasso_alpha": BEST_ALPHA, "n_features": len(SELECTED_FEATURES)})

    scores_path = "/tmp/feature_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    mlflow.log_artifact(scores_path, "feature_selection")
    selected_path = "/tmp/selected_features.txt"
    open(selected_path, "w").write("\n".join(SELECTED_FEATURES))
    mlflow.log_artifact(selected_path, "feature_selection")

    for fold_id, train_end, val_start, val_end in FOLDS:
        print(f"\n{'─'*60}")
        print(f"▶ {fold_id}  train [{TRAIN_START.date()}, {train_end})  val [{val_start}, {val_end})")

        train_pdf, val_pdf = split_fold(train_end, val_start, val_end)
        if train_pdf.empty or val_pdf.empty:
            print("  [skip] empty split")
            continue

        train_fit_pdf, _ = es_split(train_pdf)

        Xf = prepare_X(train_fit_pdf, SELECTED_FEATURES, cat_as_category=False).fillna(0)
        Xv = prepare_X(val_pdf,       SELECTED_FEATURES, cat_as_category=False).fillna(0)

        y_train_fit = train_fit_pdf["active_kw"].values
        y_val_arr   = val_pdf["active_kw"].values

        lag7_fallback = val_pdf["lag_7d_kw"].fillna(float(train_pdf["active_kw"].mean())).values.astype(np.float64)

        pipe = Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=BEST_ALPHA, max_iter=10000, random_state=7))])
        pipe.fit(Xf, y_train_fit)

        yhat_val   = blend(np.asarray(pipe.predict(Xv), dtype=np.float64), lag7_fallback)
        yhat_train = np.asarray(pipe.predict(Xf), dtype=np.float64)

        tr_r  = rmse(y_train_fit, yhat_train)
        v_r   = rmse(y_val_arr,   yhat_val)
        v_mae = mae(y_val_arr,    yhat_val)
        gap   = v_r - tr_r
        n_nz  = int((np.abs(pipe.named_steps["m"].coef_) > 1e-6).sum())

        print(f"  tr_rmse={tr_r:.2f}  val_rmse={v_r:.2f}  val_mae={v_mae:.2f}  gap={gap:.2f}  "
              f"mape={mape(y_val_arr, yhat_val):.2f}%  bias={bias(y_val_arr, yhat_val):.2f}  nonzero={n_nz}/{len(SELECTED_FEATURES)}")

        val_copy = val_pdf.copy()
        val_copy["pred"] = yhat_val
        mae_by_hour = (
            val_copy.assign(hour_=val_copy["datetime_15min"].dt.hour)
            .groupby("hour_").apply(lambda g: mae(g["active_kw"].values, g["pred"].values))
        )

        with mlflow.start_run(run_name=fold_id, nested=True):
            mlflow.set_tags({
                "fold_id": fold_id, "train_end": train_end,
                "val_start": val_start, "val_end": val_end,
                "n_train_rows": str(len(train_pdf)), "n_val_rows": str(len(val_pdf)),
            })
            mlflow.log_metrics({
                "train_rmse": tr_r, "val_rmse": v_r, "val_mae": v_mae,
                "gap_rmse": gap, "n_nonzero": float(n_nz),
                "val_mape": mape(y_val_arr, yhat_val), "val_bias": bias(y_val_arr, yhat_val),
            })
            for h, h_mae in mae_by_hour.items():
                mlflow.log_metric(f"val_mae_hour_{int(h):02d}", h_mae)

        results.append({
            "fold_id": fold_id, "train_rows": len(train_pdf), "val_rows": len(val_pdf),
            "train_rmse": tr_r, "val_rmse": v_r, "val_mae": v_mae,
            "gap_rmse": gap, "n_nonzero": n_nz,
        })

    # ── Summary ──────────────────────────────────────────────────────────────
    results_pdf = pd.DataFrame(results)
    mlflow.log_metric("mean_val_mae",   float(results_pdf["val_mae"].mean()))
    mlflow.log_metric("mean_val_rmse",  float(results_pdf["val_rmse"].mean()))
    mlflow.log_metric("mean_train_rmse",float(results_pdf["train_rmse"].mean()))
    mlflow.log_metric("mean_gap_rmse",  float(results_pdf["gap_rmse"].mean()))

    summary_path = "/tmp/backtest_lasso_results.csv"
    results_pdf.to_csv(summary_path, index=False)
    mlflow.log_artifact(summary_path, "summary")

    print(f"\n{'='*60}")
    print(f"Folds: {len(results)}")
    print(f"  mean train RMSE : {results_pdf['train_rmse'].mean():.2f} kW")
    print(f"  mean val RMSE   : {results_pdf['val_rmse'].mean():.2f} kW")
    print(f"  mean val MAE    : {results_pdf['val_mae'].mean():.2f} kW")
    print(f"  mean gap        : {results_pdf['gap_rmse'].mean():.2f} kW")
    print(f"Parent run: {parent_run.info.run_id}")

# COMMAND ----------
# ── Results table ─────────────────────────────────────────────────────────────
display(results_pdf)

# COMMAND ----------
# ── Train/Val MAE gap chart ───────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(results_pdf))
w = 0.35

ax = axes[0]
ax.bar(x - w/2, results_pdf["train_rmse"], w, label="train RMSE", color="steelblue")
ax.bar(x + w/2, results_pdf["val_rmse"],   w, label="val RMSE",   color="darkorange")
ax.set_xticks(x)
ax.set_xticklabels(results_pdf["fold_id"], rotation=40, ha="right")
ax.set_title("Lasso: Train vs Val RMSE per Fold")
ax.set_ylabel("RMSE (kW)")
ax.legend()

ax2 = axes[1]
ax2.bar(x, results_pdf["gap_rmse"], color="red")
ax2.axhline(results_pdf["gap_rmse"].mean(), color="black", linestyle="--",
            label=f"mean gap {results_pdf['gap_rmse'].mean():.0f}")
ax2.set_xticks(x)
ax2.set_xticklabels(results_pdf["fold_id"], rotation=40, ha="right")
ax2.set_title("Overfit Gap (val - train RMSE) per Fold")
ax2.set_ylabel("Gap (kW)")
ax2.legend()

plt.tight_layout()
chart_path = "/tmp/backtest_multimodel_chart.png"
fig.savefig(chart_path, dpi=120, bbox_inches="tight")
with mlflow.start_run(run_id=parent_run.info.run_id):
    mlflow.log_artifact(chart_path, "summary")
display(fig)

# COMMAND ----------
# ── Lasso coefficients — non-zero features = real signal ─────────────────────
lasso_final = Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=BEST_ALPHA, max_iter=10000, random_state=7))])
lasso_final.fit(
    prepare_X(fs_train, SELECTED_FEATURES, cat_as_category=False).fillna(0),
    fs_train["active_kw"].values,
)
coef = lasso_final.named_steps["m"].coef_
fi_pdf = (
    pd.DataFrame({"feature": SELECTED_FEATURES, "lasso_coef": coef})
    .assign(abs_coef=lambda d: d["lasso_coef"].abs())
    .sort_values("abs_coef", ascending=False)
)
nonzero = (fi_pdf["abs_coef"] > 0).sum()
print(f"Lasso non-zero features: {nonzero} / {len(SELECTED_FEATURES)}")
print(fi_pdf[["feature", "lasso_coef"]].to_string(index=False))

fi_path = "/tmp/lasso_coefficients.csv"
fi_pdf.to_csv(fi_path, index=False)
with mlflow.start_run(run_id=parent_run.info.run_id):
    mlflow.log_artifact(fi_path, "feature_selection")
