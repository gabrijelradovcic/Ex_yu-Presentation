# Databricks notebook — Train final Lasso (RMSE loss, L1 reg) + register to MLflow
# Feature selection mirrors 04_backtest.py. Alpha tuned by val RMSE.

# COMMAND ----------
# %pip install scikit-learn mlflow --quiet

# COMMAND ----------
import warnings
warnings.filterwarnings("ignore")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Config ────────────────────────────────────────────────────────────────────
FEATURE_TABLE   = "datathon.ex_yu.features__aggregate_v2"
EXPERIMENT_PATH = "/Workspace/datathon/ex_yu/validation"

TRAIN_START      = pd.Timestamp("2025-01-01")
PREDICT_START    = pd.Timestamp("2025-12-01")
FS_TRAIN_END     = "2025-09-01"
TUNING_VAL_START = "2025-09-01"
TUNING_VAL_END   = "2025-10-01"

N_FEATURES_SELECT = 15
CORR_THRESHOLD    = 0.85
BLEND_ALPHA       = 0.10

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

feature_sdf = spark.table(FEATURE_TABLE)  # noqa: F821
frame_pdf = feature_sdf.orderBy("datetime_15min").toPandas()
frame_pdf["datetime_15min"] = pd.to_datetime(frame_pdf["datetime_15min"])
frame_pdf = frame_pdf.sort_values("datetime_15min").reset_index(drop=True)
print(f"Loaded {len(frame_pdf):,} rows  ({frame_pdf['datetime_15min'].min()} → {frame_pdf['datetime_15min'].max()})")

avail_features = [c for c in FEATURE_COLS if c in frame_pdf.columns]
missing = [c for c in FEATURE_COLS if c not in frame_pdf.columns]
if missing:
    print(f"Missing (skipped): {missing}")

# COMMAND ----------
# ── Feature selection ─────────────────────────────────────────────────────────

fs_mask = (frame_pdf["datetime_15min"] >= TRAIN_START) & \
          (frame_pdf["datetime_15min"] < pd.Timestamp(FS_TRAIN_END))
fs_pdf  = frame_pdf[fs_mask].copy()

X_fs_raw = fs_pdf[avail_features].copy()
for c in CATEGORICAL_COLS:
    if c in X_fs_raw.columns:
        X_fs_raw[c] = X_fs_raw[c].astype(float)
X_fs = X_fs_raw.fillna(X_fs_raw.median())
y_fs = fs_pdf["active_kw"].values

def normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-12)

print("Computing F-statistic + mutual information scores...")
f_vals, _ = f_regression(X_fs, y_fs)
f_vals    = np.nan_to_num(f_vals, nan=0.0)
mi_vals   = mutual_info_regression(X_fs, y_fs, random_state=7)
combined  = 0.6 * normalise(f_vals) + 0.4 * normalise(mi_vals)

scores_df = pd.DataFrame({
    "feature": avail_features, "f_score": f_vals,
    "mi_score": mi_vals, "combined": combined,
}).sort_values("combined", ascending=False).reset_index(drop=True)

top_ordered = scores_df["feature"].tolist()
corr_mat    = X_fs[top_ordered].corr().abs()
to_drop: set = set()
for i, fi in enumerate(top_ordered):
    if fi in to_drop:
        continue
    for j, fj in enumerate(top_ordered):
        if j <= i or fj in to_drop:
            continue
        if corr_mat.loc[fi, fj] > CORR_THRESHOLD:
            to_drop.add(fj)

SELECTED_FEATURES = [f for f in top_ordered if f not in to_drop][:N_FEATURES_SELECT]
print(f"Dropped {len(to_drop)} correlated. Selected {len(SELECTED_FEATURES)} features:")
print(SELECTED_FEATURES)

# COMMAND ----------
# ── Tune Lasso alpha on held-out window (val RMSE criterion) ──────────────────

val_mask = (frame_pdf["datetime_15min"] >= pd.Timestamp(TUNING_VAL_START)) & \
           (frame_pdf["datetime_15min"] < pd.Timestamp(TUNING_VAL_END))

X_tune_fit = fs_pdf[SELECTED_FEATURES].fillna(0).values
y_tune_fit = fs_pdf["active_kw"].values
X_tune_val = frame_pdf[val_mask][SELECTED_FEATURES].fillna(0).values
y_tune_val = frame_pdf[val_mask]["active_kw"].values

ALPHAS = np.logspace(0, 6, 50)

def _eval_alpha(a):
    m = Pipeline([
        ("sc", StandardScaler()),
        ("m",  Lasso(alpha=a, max_iter=10000, random_state=7)),
    ])
    m.fit(X_tune_fit, y_tune_fit)
    pred = m.predict(X_tune_val)
    r = float(np.sqrt(np.mean((y_tune_val - pred) ** 2)))
    v = float(np.abs(y_tune_val - pred).mean())
    return a, r, v

print(f"\nTuning Lasso alpha ({len(ALPHAS)} values, parallel, RMSE criterion)...")
tune_results = Parallel(n_jobs=-1)(delayed(_eval_alpha)(a) for a in ALPHAS)
BEST_ALPHA, best_val_rmse, best_val_mae = min(tune_results, key=lambda x: x[1])
print(f"  Best val RMSE: {best_val_rmse:.2f}  MAE: {best_val_mae:.2f}  alpha: {BEST_ALPHA:.4f}")

# COMMAND ----------
# ── Train on full Jan–Nov window ──────────────────────────────────────────────

train_mask = (frame_pdf["datetime_15min"] >= TRAIN_START) & \
             (frame_pdf["datetime_15min"] <  PREDICT_START)
train_pdf  = frame_pdf[train_mask].copy()
print(f"\nTraining rows: {len(train_pdf):,}")

X_train = train_pdf[SELECTED_FEATURES].fillna(0).values
y_train = train_pdf["active_kw"].values

model_pipeline = Pipeline([
    ("sc", StandardScaler()),
    ("m",  Lasso(alpha=BEST_ALPHA, max_iter=10000, random_state=7)),
])
model_pipeline.fit(X_train, y_train)

y_pred_train = model_pipeline.predict(X_train)
train_rmse   = float(np.sqrt(np.mean((y_train - y_pred_train) ** 2)))
train_mae    = float(np.abs(y_train - y_pred_train).mean())
n_nonzero    = int((np.abs(model_pipeline.named_steps["m"].coef_) > 1e-6).sum())
print(f"Train RMSE: {train_rmse:.2f} kW   Train MAE: {train_mae:.2f} kW")
print(f"Non-zero coefficients: {n_nonzero} / {len(SELECTED_FEATURES)}")

# COMMAND ----------
# ── Log to MLflow ─────────────────────────────────────────────────────────────

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(EXPERIMENT_PATH)

with mlflow.start_run(run_name="lasso__final_train") as run:
    mlflow.set_tags({
        "model_id":          "lasso_v1",
        "model_type":        "Lasso (RMSE loss, L1 reg)",
        "train_start":       str(TRAIN_START.date()),
        "train_end":         str(PREDICT_START.date()),
        "train_rows":        str(len(train_pdf)),
        "n_features":        str(len(SELECTED_FEATURES)),
        "n_features_select": str(N_FEATURES_SELECT),
        "corr_threshold":    str(CORR_THRESHOLD),
        "feature_cols":      ",".join(SELECTED_FEATURES),
    })
    mlflow.log_params({
        "alpha":      BEST_ALPHA,
        "penalty":    "l1",
        "blend_alpha": BLEND_ALPHA,
    })
    mlflow.log_metrics({
        "tuning_val_rmse": best_val_rmse,
        "tuning_val_mae":  best_val_mae,
        "train_rmse":      train_rmse,
        "train_mae":       train_mae,
        "n_nonzero_coef":  float(n_nonzero),
    })

    scores_path = "/tmp/feature_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    mlflow.log_artifact(scores_path, "feature_selection")

    coef_pdf = pd.DataFrame({
        "feature": SELECTED_FEATURES,
        "coef":    model_pipeline.named_steps["m"].coef_,
    }).assign(abs_coef=lambda d: d["coef"].abs()).sort_values("abs_coef", ascending=False)
    coef_path = "/tmp/lasso_coefs.csv"
    coef_pdf.to_csv(coef_path, index=False)
    mlflow.log_artifact(coef_path, "feature_selection")

    mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        artifact_path="model",
        input_example=pd.DataFrame(X_train[:5], columns=SELECTED_FEATURES),
    )

    run_id = run.info.run_id

# ── Save pickle + features list for submission notebook ──────────────────────
import pickle, os
os.makedirs("/Workspace/datathon/ex_yu/models", exist_ok=True)

PKL_PATH      = "/Workspace/datathon/ex_yu/models/lasso_model.pkl"
FEATURES_PATH = "/Workspace/datathon/ex_yu/models/lasso_features.txt"

with open(PKL_PATH, "wb") as f:
    pickle.dump(model_pipeline, f)
with open(FEATURES_PATH, "w") as f:
    f.write("\n".join(SELECTED_FEATURES))

print(f"Saved pickle     : {PKL_PATH}")
print(f"Saved features   : {FEATURES_PATH}")
print(f"\nMLflow run ID : {run_id}")
print(f"Model URI     : runs:/{run_id}/model")
print(f"\n>>> Update submission.ipynb RUN_ID <<<")
print(f'RUN_ID = "{run_id}"')
