from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, functions as F

from datathon_axpo.config import get_feature_set_spec, get_feature_table_name
from datathon_axpo.features.builders import build_feature_set_frame


def ensure_feature_schema_exists(spark: SparkSession, feature_set_id: str | None = None) -> None:
    full_name = get_feature_table_name(feature_set_id)
    catalog, schema, _ = full_name.split(".", 2)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")


def materialize_feature_set(
    spark: SparkSession,
    feature_set_id: str | None = None,
    mode: str = "overwrite",
) -> str:
    spec = get_feature_set_spec(feature_set_id)
    table_name = get_feature_table_name(spec.id)
    ensure_feature_schema_exists(spark, spec.id)
    feature_df = build_feature_set_frame(spark, spec.id)
    (
        feature_df.write.mode(mode)
        .option("overwriteSchema", "true")
        .saveAsTable(table_name)
    )
    return table_name


def load_materialized_feature_set(
    spark: SparkSession,
    feature_set_id: str | None = None,
) -> DataFrame:
    table_name = get_feature_table_name(feature_set_id)
    if not spark.catalog.tableExists(table_name):
        resolved_id = feature_set_id or get_feature_set_spec().id
        raise RuntimeError(
            "Feature table does not exist. Run "
            f"`uv run python scripts/materialize_features.py --feature-set-id {resolved_id}` "
            "first."
        )
    return spark.table(table_name)


def summarize_feature_table(
    spark: SparkSession,
    feature_set_id: str | None = None,
) -> dict[str, object]:
    spec = get_feature_set_spec(feature_set_id)
    table_name = get_feature_table_name(spec.id)
    feature_df = spark.table(table_name)
    summary = feature_df.agg(
        F.count("*").alias("row_count"),
        F.min(spec.time_column).alias("min_time"),
        F.max(spec.time_column).alias("max_time"),
    ).collect()[0]
    return {
        "feature_set_id": spec.id,
        "table_name": table_name,
        "row_count": summary["row_count"],
        "min_time": summary["min_time"],
        "max_time": summary["max_time"],
    }
