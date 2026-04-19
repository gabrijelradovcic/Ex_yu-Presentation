# Databricks notebook source
# MAGIC %md
# MAGIC # Submission Rehearsal
# MAGIC
# MAGIC This notebook dry-runs the exact repo submission wrapper without spending a submission.
# MAGIC It uses the historical validation window as a stand-in for the hidden test horizon:
# MAGIC
# MAGIC - train on all rows with `datetime_15min < validation_start`
# MAGIC - predict `validation_start <= datetime_15min < validation_end`
# MAGIC
# MAGIC Use this to inspect:
# MAGIC
# MAGIC - which final model and feature set are configured
# MAGIC - how raw client data is transformed into aggregate features
# MAGIC - what the prediction output looks like
# MAGIC - how the wrapper scores on a known historical window

# COMMAND ----------

TEAM_NAME = "ex_yu"

# COMMAND ----------

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path.cwd()
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datathon_axpo.config import load_project_config
from datathon_axpo.evaluation import regression_metrics
from datathon_axpo.features import aggregate_client_load, build_feature_set_frame
from datathon_axpo.registry import get_feature_set_spec, get_model_spec
from datathon_axpo.submission_model import EnergyConsumptionModel
from datathon_axpo.session import get_spark

# COMMAND ----------

spark = get_spark()
config = load_project_config()
model_spec = get_model_spec(config["defaults"]["final_model_id"])
feature_spec = get_feature_set_spec(config["defaults"]["final_feature_set_id"])

rehearsal_start = pd.Timestamp(config["dates"]["validation_start"])
rehearsal_end = pd.Timestamp(config["dates"]["validation_end"])

print("Submission rehearsal config")
print(f"team_name: {TEAM_NAME}")
print(f"final_model_id: {model_spec.id}")
print(f"final_model_kind: {model_spec.kind}")
print(f"final_feature_set_id: {feature_spec.id}")
print(f"rehearsal_window: [{rehearsal_start}, {rehearsal_end})")
print(f"raw_input_table: {config['tables']['client_consumption']}")

# COMMAND ----------

raw_df = spark.table(config["tables"]["client_consumption"])
print("Raw input preview")
raw_df.orderBy("datetime_local").show(5, truncate=False)

# COMMAND ----------

# This is the same feature builder that the submission wrapper uses at scoring time.
feature_df = build_feature_set_frame(
    spark,
    feature_set_id=feature_spec.id,
    client_df=raw_df,
)

preview_columns = ["datetime_15min", "active_kw", *model_spec.feature_columns[:10]]
print("Feature preview for the rehearsal window")
display(
    feature_df.filter(
        (feature_df["datetime_15min"] >= rehearsal_start)
        & (feature_df["datetime_15min"] < rehearsal_end)
    )
    .select(*preview_columns)
    .orderBy("datetime_15min")
    .limit(20)
)

# COMMAND ----------

# This is the exact submission entrypoint used in the organizer notebook.
submission_model = EnergyConsumptionModel()
prediction_df = submission_model.predict(
    raw_df,
    predict_start=rehearsal_start,
    predict_end=rehearsal_end,
)

print("Prediction preview")
display(prediction_df.orderBy("datetime_15min").limit(20))
print(f"prediction_rows: {prediction_df.count()}")

# COMMAND ----------

aggregate_df = aggregate_client_load(raw_df)
actual_df = (
    aggregate_df.filter(
        (aggregate_df["datetime_15min"] >= rehearsal_start)
        & (aggregate_df["datetime_15min"] < rehearsal_end)
    )
    .select("datetime_15min", "active_kw")
)

result_pdf = (
    prediction_df.join(actual_df, on="datetime_15min", how="inner")
    .orderBy("datetime_15min")
    .toPandas()
)

metrics = regression_metrics(result_pdf["active_kw"], result_pdf["prediction"])
print("Rehearsal metrics")
for key, value in metrics.items():
    print(f"{key}: {value:.4f}")

display(result_pdf.head(20))

# COMMAND ----------

print("Feature columns used by the configured final model")
for name in model_spec.feature_columns:
    print(f"- {name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## How This Maps To A Real Submission
# MAGIC
# MAGIC In the organizer `submission` notebook:
# MAGIC
# MAGIC 1. Keep the provided scoring cells unchanged.
# MAGIC 2. Replace only the model-definition cell with the import from `notebooks/submission_template.py`.
# MAGIC 3. The scoring job will pass a full input Spark DataFrame into `EnergyConsumptionModel.predict(...)`.
# MAGIC 4. The wrapper will rebuild features in Spark, retrain once on all rows before `predict_start`, and return:
# MAGIC    - `datetime_15min`
# MAGIC    - `prediction`
# MAGIC
# MAGIC This rehearsal notebook does the same thing, but on the historical validation window instead of the hidden test period.
