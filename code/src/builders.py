from __future__ import annotations

import math
from typing import Iterable

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.window import Window

from datathon_axpo.config import ProjectConfig, get_feature_set_spec
from datathon_axpo.features.calendar import build_calendar_lookup, build_time_lookup

DAY_AHEAD_1D_LAG_CUTOFF_MINUTE = 12 * 60
OIL_PRICE_COLUMNS = ("brent_close_usd", "wti_close_usd", "eurusd", "brent_close_eur")


def load_client_consumption(spark: SparkSession) -> DataFrame:
    return spark.table(ProjectConfig.load().tables["client_consumption"])


def load_hourly_forecast(spark: SparkSession, table_name: str, value_alias: str) -> DataFrame:
    """Return an hourly forecast table keyed by local hour."""
    return (
        spark.table(table_name)
        .select(
            F.date_trunc("hour", F.col("datetime_local")).alias("hour_local"),
            F.col("value").cast("double").alias(value_alias),
        )
        # Around DST fallback the same local hour can appear twice. Averaging keeps the join 1:1.
        .groupBy("hour_local")
        .agg(F.avg(value_alias).alias(value_alias))
    )


def load_day_ahead_oil_prices(spark: SparkSession) -> DataFrame:
    return spark.table(ProjectConfig.load().tables["oil_prices_daily"]).select(
        F.date_add("date", 1).alias("date_local"),
        *[F.col(column).cast("double").alias(column) for column in OIL_PRICE_COLUMNS],
    )


def aggregate_client_load(client_df: DataFrame) -> DataFrame:
    """Aggregate the raw client table to one row per 15-minute local interval."""
    return (
        client_df.withColumn(
            "datetime_15min",
            F.window("datetime_local", "15 minutes").start,
        )
        .groupBy("datetime_15min")
        .agg(
            F.sum("active_kw").alias("active_kw"),
            F.countDistinct("client_id").alias("active_client_count"),
        )
        .orderBy("datetime_15min")
    )


def _attach_shifted_lags(base_df: DataFrame, offsets: Iterable[int]) -> DataFrame:
    output = base_df
    for offset_days in offsets:
        lagged = base_df.select(
            (F.col("datetime_15min") + F.expr(f"INTERVAL {offset_days} DAYS")).alias(
                "datetime_15min"
            ),
            F.col("active_kw").alias(f"lag_{offset_days}d_kw"),
            F.col("active_client_count").alias(f"lag_{offset_days}d_client_count"),
        )
        output = output.join(lagged, on="datetime_15min", how="left")
    return output


def is_day_ahead_1d_lag_available(hour: int, minute: int) -> bool:
    return hour * 60 + minute <= DAY_AHEAD_1D_LAG_CUTOFF_MINUTE


def _attach_cutoff_aware_lag_1d(base_df: DataFrame) -> DataFrame:
    lagged = base_df.select(
        (F.col("datetime_15min") + F.expr("INTERVAL 1 DAY")).alias("datetime_15min"),
        F.col("active_kw").alias("lag_1d_kw"),
    )
    minute_of_day = F.hour("datetime_15min") * F.lit(60) + F.minute("datetime_15min")
    return base_df.join(lagged, on="datetime_15min", how="left").withColumn(
        "lag_1d_kw",
        F.when(
            minute_of_day <= F.lit(DAY_AHEAD_1D_LAG_CUTOFF_MINUTE),
            F.col("lag_1d_kw"),
        ).otherwise(F.lit(None).cast("double")),
    )


def _attach_calendar_features(
    spark: SparkSession,
    frame: DataFrame,
    extra_columns: Iterable[str] = (),
) -> DataFrame:
    bounds = frame.select(
        F.min("datetime_15min").alias("min_ts"),
        F.max("datetime_15min").alias("max_ts"),
    ).collect()[0]

    calendar_columns = [
        "date_local",
        "is_holiday",
        "is_special_event_day",
        "is_bridge_day",
        *list(extra_columns),
    ]
    calendar_pdf = build_calendar_lookup(bounds["min_ts"], bounds["max_ts"])[calendar_columns]
    calendar_df = spark.createDataFrame(calendar_pdf).dropDuplicates(["date_local"])

    return frame.join(
        calendar_df,
        on=F.to_date(frame["datetime_15min"]) == calendar_df["date_local"],
        how="left",
    ).drop(calendar_df["date_local"])


def _attach_time_zone_features(spark: SparkSession, frame: DataFrame) -> DataFrame:
    time_pdf = build_time_lookup(
        frame.select("datetime_15min").orderBy("datetime_15min").toPandas()["datetime_15min"]
    )
    time_df = spark.createDataFrame(time_pdf).dropDuplicates(["datetime_15min"])
    return frame.join(time_df, on="datetime_15min", how="left")


def _cyclical_pair(
    frame: DataFrame,
    *,
    source: "F.Column",
    period: float,
    prefix: str,
) -> DataFrame:
    angle = source * F.lit(2.0 * math.pi / period)
    return frame.withColumn(f"{prefix}_sin", F.sin(angle)).withColumn(
        f"{prefix}_cos", F.cos(angle)
    )


def _build_aggregate_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
    include_regime_features: bool = False,
    include_dst_features: bool = False,
) -> DataFrame:
    """Build the registered aggregate feature frame used by local workflows."""
    if client_df is None:
        client_df = load_client_consumption(spark)

    base = aggregate_client_load(client_df)
    base = _attach_cutoff_aware_lag_1d(base)
    base = _attach_shifted_lags(base, offsets=[2, 7, 14, 21, 28])

    lag_sum = (
        F.coalesce(F.col("lag_7d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_14d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_21d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_28d_kw"), F.lit(0.0))
    )
    lag_count = (
        F.when(F.col("lag_7d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_14d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_21d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_28d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
    )

    base = (
        base.withColumn(
            "lag_mean_4w_kw",
            F.when(lag_count > 0, lag_sum / lag_count).otherwise(F.lit(None).cast("double")),
        )
        .withColumn(
            "kw_trend_7_28",
            F.when(
                F.col("lag_28d_kw") > 0,
                F.col("lag_7d_kw") / F.col("lag_28d_kw"),
            ).otherwise(F.lit(1.0)),
        )
        .withColumn(
            "client_count_trend_7_28",
            F.when(
                F.col("lag_28d_client_count") > 0,
                F.col("lag_7d_client_count") / F.col("lag_28d_client_count"),
            ).otherwise(F.lit(1.0)),
        )
    )

    base = base.withColumn("hour_local", F.date_trunc("hour", F.col("datetime_15min")))

    tables = ProjectConfig.load().tables
    demand_df = load_hourly_forecast(spark, tables["demand_forecast"], "demand_forecast")
    pv_df = load_hourly_forecast(spark, tables["pv_forecast"], "pv_forecast")
    wind_df = load_hourly_forecast(spark, tables["wind_forecast"], "wind_forecast")

    frame = (
        base.join(demand_df, on="hour_local", how="left")
        .join(pv_df, on="hour_local", how="left")
        .join(wind_df, on="hour_local", how="left")
    )

    calendar_extra_columns = []
    if include_regime_features:
        calendar_extra_columns.extend(["is_pre_holiday", "is_post_holiday", "day_type"])
    if include_dst_features:
        calendar_extra_columns.extend(
            [
                "is_dst_transition_day",
                "day_has_23h",
                "day_has_25h",
                "daylight_minutes",
                "sunrise_minute_local",
                "sunset_minute_local",
            ]
        )
    frame = _attach_calendar_features(spark, frame, extra_columns=calendar_extra_columns)
    if include_dst_features:
        frame = _attach_time_zone_features(spark, frame)

    weekday_col = ((F.dayofweek("datetime_15min") + F.lit(5)) % F.lit(7)).cast("int")
    minute_of_day = (
        F.hour("datetime_15min") * F.lit(60) + F.minute("datetime_15min")
    ).cast("double")
    hour_fraction = (
        F.hour("datetime_15min") + F.minute("datetime_15min") / F.lit(60.0)
    ).cast("double")

    frame = (
        frame.withColumn("date_local", F.to_date("datetime_15min"))
        .withColumn("hour", F.hour("datetime_15min").cast("int"))
        .withColumn("quarter_hour", (F.minute("datetime_15min") / F.lit(15)).cast("int"))
        .withColumn("day_of_week", weekday_col)
        .withColumn("month", F.month("datetime_15min").cast("int"))
        .withColumn("week_of_year", F.weekofyear("datetime_15min").cast("int"))
        .withColumn("day_of_year", F.dayofyear("datetime_15min").cast("int"))
        .withColumn("is_weekend", F.when(weekday_col >= 5, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("is_holiday", F.coalesce(F.col("is_holiday"), F.lit(0)))
        .withColumn("is_bridge_day", F.coalesce(F.col("is_bridge_day"), F.lit(0)))
        .withColumn(
            "is_special_event_day",
            F.coalesce(F.col("is_special_event_day"), F.lit(0)),
        )
    )

    frame = _cyclical_pair(frame, source=hour_fraction, period=24.0, prefix="hour")
    frame = _cyclical_pair(frame, source=F.col("day_of_week"), period=7.0, prefix="dow")
    frame = _cyclical_pair(frame, source=(F.col("month") - F.lit(1)), period=12.0, prefix="month")

    if include_regime_features:
        frame = (
            frame.withColumn(
                "quarter_hour_of_day",
                (F.col("hour") * F.lit(4) + F.col("quarter_hour")).cast("int"),
            )
            .withColumn(
                "quarter_hour_of_week",
                (F.col("day_of_week") * F.lit(96) + F.col("quarter_hour_of_day")).cast("int"),
            )
            .withColumn("is_pre_holiday", F.coalesce(F.col("is_pre_holiday"), F.lit(0)).cast("int"))
            .withColumn("is_post_holiday", F.coalesce(F.col("is_post_holiday"), F.lit(0)).cast("int"))
            .withColumn(
                "day_type",
                F.coalesce(F.col("day_type"), F.lit(0)).cast("int"),
            )
        )

    if include_dst_features:
        frame = (
            frame.withColumn("is_dst", F.coalesce(F.col("is_dst"), F.lit(0)).cast("int"))
            .withColumn("utc_offset_hours", F.col("utc_offset_hours").cast("double"))
            .withColumn(
                "is_dst_transition_day",
                F.coalesce(F.col("is_dst_transition_day"), F.lit(0)).cast("int"),
            )
            .withColumn("day_has_23h", F.coalesce(F.col("day_has_23h"), F.lit(0)).cast("int"))
            .withColumn("day_has_25h", F.coalesce(F.col("day_has_25h"), F.lit(0)).cast("int"))
            .withColumn("daylight_minutes", F.col("daylight_minutes").cast("double"))
            .withColumn(
                "minutes_from_sunrise",
                (minute_of_day - F.col("sunrise_minute_local")).cast("double"),
            )
            .withColumn(
                "minutes_from_sunset",
                (minute_of_day - F.col("sunset_minute_local")).cast("double"),
            )
            .drop("sunrise_minute_local", "sunset_minute_local")
        )

    return frame.orderBy("datetime_15min")


def build_aggregate_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
) -> DataFrame:
    return _build_aggregate_feature_frame(spark, client_df=client_df)


def build_aggregate_regime_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
) -> DataFrame:
    return _build_aggregate_feature_frame(spark, client_df=client_df, include_regime_features=True)


def build_aggregate_regime_dst_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
) -> DataFrame:
    return _build_aggregate_feature_frame(
        spark,
        client_df=client_df,
        include_regime_features=True,
        include_dst_features=True,
    )


def build_aggregate_oil_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
) -> DataFrame:
    frame = build_aggregate_feature_frame(spark, client_df=client_df)
    return frame.join(load_day_ahead_oil_prices(spark), on="date_local", how="left")


def load_hourly_forecast_with_change(
    spark: SparkSession,
    table_name: str,
    value_alias: str,
) -> DataFrame:
    """Return hourly forecast table with pct-change vs the prior hour."""
    w = Window.orderBy("hour_local")
    return (
        spark.table(table_name)
        .select(
            F.date_trunc("hour", F.col("datetime_local")).alias("hour_local"),
            F.col("value").cast("double").alias(value_alias),
        )
        .groupBy("hour_local")
        .agg(F.avg(value_alias).alias(value_alias))
        .withColumn(f"_{value_alias}_prev", F.lag(value_alias, 1).over(w))
        .withColumn(
            f"{value_alias}_pct_change",
            F.when(
                F.col(f"_{value_alias}_prev").isNotNull()
                & (F.col(f"_{value_alias}_prev") != 0),
                (F.col(value_alias) - F.col(f"_{value_alias}_prev"))
                / F.abs(F.col(f"_{value_alias}_prev")),
            ).otherwise(F.lit(0.0)),
        )
        .drop(f"_{value_alias}_prev")
    )


def _attach_rolling_features(base_df: DataFrame) -> DataFrame:
    """Add leakage-free rolling mean and historical slot-mean columns.

    All windows use only data that is realistically available at the day-ahead
    12:00 cutoff (i.e., shifted at least 2 hours into the past).
    """
    ts = F.col("datetime_15min").cast("long")

    # 24-hour rolling mean: data in window [−26h, −2h] relative to target slot
    w_24h = Window.orderBy(ts).rangeBetween(-26 * 3600, -2 * 3600)
    # 7-day rolling mean: data in window [−9d, −2d]
    w_7d = Window.orderBy(ts).rangeBetween(-9 * 24 * 3600, -2 * 24 * 3600)
    # Per (hour, minute) slot: expanding mean of all data > 7 days old to avoid leakage
    w_slot = (
        Window.partitionBy(F.hour("datetime_15min"), F.minute("datetime_15min"))
        .orderBy(ts)
        .rangeBetween(Window.unboundedPreceding, -7 * 24 * 3600)
    )
    return (
        base_df
        .withColumn("rolling_24h_kw", F.avg("active_kw").over(w_24h))
        .withColumn("rolling_7d_kw", F.avg("active_kw").over(w_7d))
        .withColumn("hist_slot_mean_kw", F.avg("active_kw").over(w_slot))
    )


def build_aggregate_v2_feature_frame(
    spark: SparkSession,
    client_df: DataFrame | None = None,
) -> DataFrame:
    """V2 feature frame: extends regime+DST base with rolling, historical-slot,
    pct-change, and additional cyclical features.

    New vs aggregate_regime_dst_v1:
    - rolling_24h_kw, rolling_7d_kw, hist_slot_mean_kw
    - demand/pv/wind pct-change vs prior hour
    - slot_index_of_day (1-96 interval index)
    - minute_sin/cos, dom_sin/dom_cos cyclical encodings
    """
    if client_df is None:
        client_df = load_client_consumption(spark)

    base = aggregate_client_load(client_df)
    base = _attach_rolling_features(base)
    base = _attach_cutoff_aware_lag_1d(base)
    base = _attach_shifted_lags(base, offsets=[2, 7, 14, 21, 28])

    lag_sum = (
        F.coalesce(F.col("lag_7d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_14d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_21d_kw"), F.lit(0.0))
        + F.coalesce(F.col("lag_28d_kw"), F.lit(0.0))
    )
    lag_count = (
        F.when(F.col("lag_7d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_14d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_21d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        + F.when(F.col("lag_28d_kw").isNotNull(), F.lit(1)).otherwise(F.lit(0))
    )
    base = (
        base
        .withColumn(
            "lag_mean_4w_kw",
            F.when(lag_count > 0, lag_sum / lag_count).otherwise(F.lit(None).cast("double")),
        )
        .withColumn(
            "kw_trend_7_28",
            F.when(F.col("lag_28d_kw") > 0, F.col("lag_7d_kw") / F.col("lag_28d_kw")).otherwise(F.lit(1.0)),
        )
        .withColumn(
            "client_count_trend_7_28",
            F.when(
                F.col("lag_28d_client_count") > 0,
                F.col("lag_7d_client_count") / F.col("lag_28d_client_count"),
            ).otherwise(F.lit(1.0)),
        )
    )

    base = base.withColumn("hour_local", F.date_trunc("hour", F.col("datetime_15min")))

    tables = ProjectConfig.load().tables
    demand_df = load_hourly_forecast_with_change(spark, tables["demand_forecast"], "demand_forecast")
    pv_df = load_hourly_forecast_with_change(spark, tables["pv_forecast"], "pv_forecast")
    wind_df = load_hourly_forecast_with_change(spark, tables["wind_forecast"], "wind_forecast")

    frame = (
        base
        .join(demand_df, on="hour_local", how="left")
        .join(pv_df, on="hour_local", how="left")
        .join(wind_df, on="hour_local", how="left")
    )

    calendar_extra_columns = [
        "is_pre_holiday", "is_post_holiday", "day_type",
        "is_dst_transition_day", "day_has_23h", "day_has_25h",
        "daylight_minutes", "sunrise_minute_local", "sunset_minute_local",
    ]
    frame = _attach_calendar_features(spark, frame, extra_columns=calendar_extra_columns)
    frame = _attach_time_zone_features(spark, frame)

    weekday_col = ((F.dayofweek("datetime_15min") + F.lit(5)) % F.lit(7)).cast("int")
    minute_of_day = (F.hour("datetime_15min") * F.lit(60) + F.minute("datetime_15min")).cast("double")
    hour_fraction = (F.hour("datetime_15min") + F.minute("datetime_15min") / F.lit(60.0)).cast("double")
    minute_within_hour = F.minute("datetime_15min").cast("double")
    day_of_month_zero = (F.dayofmonth("datetime_15min") - F.lit(1)).cast("double")

    frame = (
        frame
        .withColumn("date_local", F.to_date("datetime_15min"))
        .withColumn("hour", F.hour("datetime_15min").cast("int"))
        .withColumn("quarter_hour", (F.minute("datetime_15min") / F.lit(15)).cast("int"))
        .withColumn("day_of_week", weekday_col)
        .withColumn("month", F.month("datetime_15min").cast("int"))
        .withColumn("week_of_year", F.weekofyear("datetime_15min").cast("int"))
        .withColumn("day_of_year", F.dayofyear("datetime_15min").cast("int"))
        .withColumn("day_of_month", F.dayofmonth("datetime_15min").cast("int"))
        .withColumn("is_weekend", F.when(weekday_col >= 5, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("is_holiday", F.coalesce(F.col("is_holiday"), F.lit(0)))
        .withColumn("is_bridge_day", F.coalesce(F.col("is_bridge_day"), F.lit(0)))
        .withColumn("is_special_event_day", F.coalesce(F.col("is_special_event_day"), F.lit(0)))
        .withColumn("quarter_hour_of_day", (F.col("hour") * F.lit(4) + F.col("quarter_hour")).cast("int"))
        .withColumn(
            "slot_index_of_day",
            (F.col("hour") * F.lit(4) + F.col("quarter_hour") + F.lit(1)).cast("int"),
        )
        .withColumn(
            "quarter_hour_of_week",
            (F.col("day_of_week") * F.lit(96) + F.col("quarter_hour_of_day")).cast("int"),
        )
        .withColumn("is_pre_holiday", F.coalesce(F.col("is_pre_holiday"), F.lit(0)).cast("int"))
        .withColumn("is_post_holiday", F.coalesce(F.col("is_post_holiday"), F.lit(0)).cast("int"))
        .withColumn("day_type", F.coalesce(F.col("day_type"), F.lit(0)).cast("int"))
        .withColumn("is_dst", F.coalesce(F.col("is_dst"), F.lit(0)).cast("int"))
        .withColumn("utc_offset_hours", F.col("utc_offset_hours").cast("double"))
        .withColumn("is_dst_transition_day", F.coalesce(F.col("is_dst_transition_day"), F.lit(0)).cast("int"))
        .withColumn("day_has_23h", F.coalesce(F.col("day_has_23h"), F.lit(0)).cast("int"))
        .withColumn("day_has_25h", F.coalesce(F.col("day_has_25h"), F.lit(0)).cast("int"))
        .withColumn("daylight_minutes", F.col("daylight_minutes").cast("double"))
        .withColumn("minutes_from_sunrise", (minute_of_day - F.col("sunrise_minute_local")).cast("double"))
        .withColumn("minutes_from_sunset", (minute_of_day - F.col("sunset_minute_local")).cast("double"))
        .drop("sunrise_minute_local", "sunset_minute_local")
    )

    frame = _cyclical_pair(frame, source=hour_fraction, period=24.0, prefix="hour")
    frame = _cyclical_pair(frame, source=F.col("day_of_week"), period=7.0, prefix="dow")
    frame = _cyclical_pair(frame, source=(F.col("month") - F.lit(1)), period=12.0, prefix="month")
    frame = _cyclical_pair(frame, source=minute_within_hour, period=60.0, prefix="minute")
    frame = _cyclical_pair(frame, source=day_of_month_zero, period=31.0, prefix="dom")

    return frame.orderBy("datetime_15min")


FEATURE_BUILDERS = {
    "aggregate_v1": build_aggregate_feature_frame,
    "aggregate_regime_v1": build_aggregate_regime_feature_frame,
    "aggregate_regime_dst_v1": build_aggregate_regime_dst_feature_frame,
    "aggregate_oil_v1": build_aggregate_oil_feature_frame,
    "aggregate_v2": build_aggregate_v2_feature_frame,
}


def build_feature_set_frame(
    spark: SparkSession,
    feature_set_id: str,
    client_df: DataFrame | None = None,
) -> DataFrame:
    spec = get_feature_set_spec(feature_set_id)
    if spec.builder not in FEATURE_BUILDERS:
        raise KeyError(f"No feature builder registered for {spec.builder}")
    return FEATURE_BUILDERS[spec.builder](spark, client_df=client_df)


def build_feature_frame(spark: SparkSession, client_df: DataFrame | None = None) -> DataFrame:
    """Backward-compatible alias for the default registered feature set."""
    spec = get_feature_set_spec()
    return build_feature_set_frame(spark, spec.id, client_df=client_df)
