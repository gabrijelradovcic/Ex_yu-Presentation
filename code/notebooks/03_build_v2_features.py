# Databricks notebook — Feature Engineering V2 (self-contained)
# Builds datathon.ex_yu.features__aggregate_v2
# No external package dependencies — runs directly in Databricks.

# COMMAND ----------
import math
import warnings

warnings.filterwarnings("ignore")

import holidays
import pandas as pd
from zoneinfo import ZoneInfo

from pyspark.sql import functions as F, Window
# `spark` is provided automatically by the Databricks notebook runtime

# ── Config ───────────────────────────────────────────────────────────────────
OUTPUT_TABLE = "datathon.ex_yu.features__aggregate_v2"
CLIENT_TABLE = "datathon.shared.client_consumption"
DEMAND_TABLE = "datathon.shared.demand_forecast"
PV_TABLE = "datathon.shared.pv_production_forecast"
WIND_TABLE = "datathon.shared.wind_production_forecast"
WEATHER_TABLE = "datathon.ex_yu.weather"  # optional — skipped if missing
MACRO_TABLE = "datathon.ex_yu.macro_features"  # optional — skipped if missing

MARKET_TZ = ZoneInfo("Europe/Madrid")
DAY_AHEAD_CUTOFF_M = 12 * 60  # 12:00 local → no 1d lag for later intervals
SOLAR_LAT = 40.4168
SOLAR_LON = -3.7038

SPECIAL_EVENT_DATES = {
    "2025-09-11",
    "2025-09-15",
    "2025-10-09",
    "2025-10-12",
    "2025-10-13",
    "2025-11-01",
    "2025-11-03",
    "2026-01-01",
    "2026-01-06",
}

print(f"Output: {OUTPUT_TABLE}")

# COMMAND ----------
# ── Helper: calendar lookup (pandas) ─────────────────────────────────────────


def _daylight_minutes(day: pd.Timestamp, utc_offset_h: float):
    gamma = 2.0 * math.pi * (day.dayofyear - 1) / 365.0
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    eot = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    lat = math.radians(SOLAR_LAT)
    cos_ha = math.cos(math.radians(90.833)) / (
        math.cos(lat) * math.cos(decl)
    ) - math.tan(lat) * math.tan(decl)
    ha = math.degrees(math.acos(max(-1.0, min(1.0, cos_ha))))
    noon = 720.0 - 4.0 * SOLAR_LON - eot + utc_offset_h * 60.0
    return noon + 4.0 * ha - (noon - 4.0 * ha), noon - 4.0 * ha, noon + 4.0 * ha


def build_calendar_lookup(start_ts, end_ts) -> pd.DataFrame:
    start = pd.Timestamp(start_ts).normalize() - pd.Timedelta(days=35)
    end = pd.Timestamp(end_ts).normalize() + pd.Timedelta(days=35)
    days = pd.date_range(start, end, freq="D")

    es_holidays = holidays.country_holidays("ES", years=sorted({d.year for d in days}))
    special = {pd.Timestamp(d).date() for d in SPECIAL_EVENT_DATES}

    rows = []
    for day in days:
        dt = day.date()
        is_h = int(dt in es_holidays)
        is_s = int(dt in special)

        utc_off = (
            pd.Timestamp(day.date())
            .replace(hour=12)
            .tz_localize(MARKET_TZ)
            .utcoffset()
            .total_seconds()
            / 3600.0
        )
        day_len = int(
            (
                (pd.Timestamp(day.date()) + pd.Timedelta(days=1))
                .tz_localize(MARKET_TZ)
                .tz_convert("UTC")
                - pd.Timestamp(day.date()).tz_localize(MARKET_TZ).tz_convert("UTC")
            ).total_seconds()
            / 60
        )
        dl, sunrise, sunset = _daylight_minutes(day, utc_off)
        rows.append(
            {
                "date_local": dt,
                "is_holiday": is_h,
                "is_special_event_day": is_s,
                "is_dst_transition_day": int(day_len != 1440),
                "day_has_23h": int(day_len == 23 * 60),
                "day_has_25h": int(day_len == 25 * 60),
                "daylight_minutes": round(dl, 3),
                "sunrise_minute_local": round(sunrise, 3),
                "sunset_minute_local": round(sunset, 3),
            }
        )

    pdf = pd.DataFrame(rows)
    holiday_like = pdf["is_holiday"].astype(bool) | pdf["is_special_event_day"].astype(
        bool
    )
    wd = pd.to_datetime(pdf["date_local"]).dt.weekday
    prev_h = holiday_like.shift(1, fill_value=False)
    next_h = holiday_like.shift(-1, fill_value=False)

    pdf["is_bridge_day"] = (
        ~holiday_like
        & (wd < 5)
        & (
            ((wd == 0) & prev_h)
            | ((wd == 4) & next_h)
            | (wd.isin([1, 2, 3]) & (prev_h | next_h))
        )
    ).astype(int)
    pdf["is_pre_holiday"] = (~holiday_like & next_h).astype(int)
    pdf["is_post_holiday"] = (~holiday_like & prev_h).astype(int)

    pdf["day_type"] = 0
    pdf.loc[wd >= 5, "day_type"] = 1
    pdf.loc[pdf["is_holiday"] == 1, "day_type"] = 2
    pdf.loc[pdf["is_bridge_day"] == 1, "day_type"] = 3
    pdf.loc[pdf["is_special_event_day"] == 1, "day_type"] = 4

    holiday_dates = pdf.loc[holiday_like, "date_local"].values
    pdf["date_ord"] = pd.to_datetime(pdf["date_local"]).apply(lambda d: d.toordinal())
    hol_ords = sorted(
        pd.to_datetime(holiday_dates).to_series().apply(lambda d: d.toordinal()).values
    )

    def _days_since(ord_val):
        prev = [h for h in hol_ords if h <= ord_val]
        return ord_val - prev[-1] if prev else 999

    def _days_until(ord_val):
        nxt = [h for h in hol_ords if h > ord_val]
        return nxt[0] - ord_val if nxt else 999

    pdf["days_since_holiday"] = pdf["date_ord"].apply(_days_since)
    pdf["days_until_holiday"] = pdf["date_ord"].apply(_days_until)
    pdf.drop(columns=["date_ord"], inplace=True)

    return pdf


def build_time_lookup(timestamps) -> pd.DataFrame:
    ts = (
        pd.Series(pd.to_datetime(timestamps))
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    loc = ts.dt.tz_localize(MARKET_TZ, ambiguous=False, nonexistent="NaT")
    return pd.DataFrame(
        {
            "datetime_15min": ts,
            "is_dst": loc.map(
                lambda v: int(v.dst() != pd.Timedelta(0)) if pd.notna(v) else 0
            ),
            "utc_offset_hours": loc.map(
                lambda v: v.utcoffset().total_seconds() / 3600 if pd.notna(v) else None
            ),
        }
    )


# COMMAND ----------
# ── 1. Aggregate client consumption to portfolio level ────────────────────────

client_df = spark.table(CLIENT_TABLE)
print(f"Raw client rows: {client_df.count():,}")

base = (
    client_df.withColumn(
        "datetime_15min", F.window("datetime_local", "15 minutes").start
    )
    .groupBy("datetime_15min")
    .agg(
        F.sum("active_kw").alias("active_kw"),
        F.countDistinct("client_id").alias("active_client_count"),
    )
    .orderBy("datetime_15min")
)

print(f"Portfolio rows: {base.count():,}")

# COMMAND ----------
# ── 2. Rolling features (all leakage-free) ────────────────────────────────────

ts_col = F.col("datetime_15min").cast("long")

# 24 h rolling mean: window [−26 h, −2 h] from each target slot
w_24h = Window.orderBy(ts_col).rangeBetween(-26 * 3600, -2 * 3600)
# 7 d rolling mean: window [−9 d, −2 d]
w_7d = Window.orderBy(ts_col).rangeBetween(-9 * 24 * 3600, -2 * 24 * 3600)
# Per (hour, minute) expanding mean, excluding last 7 days to avoid leakage
w_slot = (
    Window.partitionBy(F.hour("datetime_15min"), F.minute("datetime_15min"))
    .orderBy(ts_col)
    .rangeBetween(Window.unboundedPreceding, -7 * 24 * 3600)
)

base = (
    base.withColumn("rolling_24h_kw", F.avg("active_kw").over(w_24h))
    .withColumn("rolling_7d_kw", F.avg("active_kw").over(w_7d))
    .withColumn("hist_slot_mean_kw", F.avg("active_kw").over(w_slot))
)

# COMMAND ----------
# ── 3. Lag features ──────────────────────────────────────────────────────────

# 1-day lag, cutoff-aware: null for intervals after 12:00 local
lag_1d = base.select(
    (F.col("datetime_15min") + F.expr("INTERVAL 1 DAY")).alias("datetime_15min"),
    F.col("active_kw").alias("lag_1d_kw"),
)
minute_of_day = F.hour("datetime_15min") * 60 + F.minute("datetime_15min")
base = base.join(lag_1d, on="datetime_15min", how="left").withColumn(
    "lag_1d_kw",
    F.when(minute_of_day <= DAY_AHEAD_CUTOFF_M, F.col("lag_1d_kw")).otherwise(
        F.lit(None).cast("double")
    ),
)

# Offset lags: 2, 7, 14, 21, 28 days
for offset in [2, 7, 14, 21, 28]:
    lagged = base.select(
        (F.col("datetime_15min") + F.expr(f"INTERVAL {offset} DAYS")).alias(
            "datetime_15min"
        ),
        F.col("active_kw").alias(f"lag_{offset}d_kw"),
        F.col("active_client_count").alias(f"lag_{offset}d_client_count"),
    )
    base = base.join(lagged, on="datetime_15min", how="left")

# 4-week mean + trends
lag_sum = (
    F.coalesce(F.col("lag_7d_kw"), F.lit(0.0))
    + F.coalesce(F.col("lag_14d_kw"), F.lit(0.0))
    + F.coalesce(F.col("lag_21d_kw"), F.lit(0.0))
    + F.coalesce(F.col("lag_28d_kw"), F.lit(0.0))
)
lag_cnt = (
    F.when(F.col("lag_7d_kw").isNotNull(), 1).otherwise(0)
    + F.when(F.col("lag_14d_kw").isNotNull(), 1).otherwise(0)
    + F.when(F.col("lag_21d_kw").isNotNull(), 1).otherwise(0)
    + F.when(F.col("lag_28d_kw").isNotNull(), 1).otherwise(0)
)
base = (
    base.withColumn(
        "lag_mean_4w_kw",
        F.when(lag_cnt > 0, lag_sum / lag_cnt).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "kw_trend_7_28",
        F.when(
            F.col("lag_28d_kw") > 0, F.col("lag_7d_kw") / F.col("lag_28d_kw")
        ).otherwise(F.lit(1.0)),
    )
    .withColumn(
        "client_count_trend_7_28",
        F.when(
            F.col("lag_28d_client_count") > 0,
            F.col("lag_7d_client_count") / F.col("lag_28d_client_count"),
        ).otherwise(F.lit(1.0)),
    )
    # Ratio features: normalise recent lag vs historical profile
    .withColumn(
        "kw_per_client_7d",
        F.when(
            F.col("lag_7d_client_count") > 0,
            F.col("lag_7d_kw") / F.col("lag_7d_client_count"),
        ).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "lag_ratio_7_mean",
        F.when(
            F.col("hist_slot_mean_kw").isNotNull() & (F.col("hist_slot_mean_kw") > 0),
            F.col("lag_7d_kw") / F.col("hist_slot_mean_kw"),
        ).otherwise(F.lit(1.0)),
    )
    .withColumn(
        "lag_ratio_2_7",
        F.when(
            F.col("lag_7d_kw") > 0, F.col("lag_2d_kw") / F.col("lag_7d_kw")
        ).otherwise(F.lit(1.0)),
    )
    .withColumn(
        "lag_ratio_1_7",
        F.when(
            F.col("lag_1d_kw").isNotNull() & (F.col("lag_7d_kw") > 0),
            F.col("lag_1d_kw") / F.col("lag_7d_kw"),
        ).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "lag_ratio_28_mean",
        F.when(
            F.col("hist_slot_mean_kw").isNotNull() & (F.col("hist_slot_mean_kw") > 0),
            F.col("lag_28d_kw") / F.col("hist_slot_mean_kw"),
        ).otherwise(F.lit(1.0)),
    )
    .withColumn(
        "lag_diff_7_14_kw", (F.col("lag_7d_kw") - F.col("lag_14d_kw")).cast("double")
    )
    .withColumn(
        "lag_diff_7_28_kw", (F.col("lag_7d_kw") - F.col("lag_28d_kw")).cast("double")
    )
    .withColumn(
        "lag_diff_2_7_kw", (F.col("lag_2d_kw") - F.col("lag_7d_kw")).cast("double")
    )
    .withColumn(
        "lag_4w_std_kw",
        F.when(
            lag_cnt >= 2,
            F.sqrt(
                (
                    F.coalesce(
                        (F.col("lag_7d_kw") - lag_sum / lag_cnt) ** 2, F.lit(0.0)
                    )
                    + F.coalesce(
                        (F.col("lag_14d_kw") - lag_sum / lag_cnt) ** 2, F.lit(0.0)
                    )
                    + F.coalesce(
                        (F.col("lag_21d_kw") - lag_sum / lag_cnt) ** 2, F.lit(0.0)
                    )
                    + F.coalesce(
                        (F.col("lag_28d_kw") - lag_sum / lag_cnt) ** 2, F.lit(0.0)
                    )
                )
                / lag_cnt
            ),
        ).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "lag_4w_min_kw",
        F.least(
            F.col("lag_7d_kw"),
            F.col("lag_14d_kw"),
            F.col("lag_21d_kw"),
            F.col("lag_28d_kw"),
        ),
    )
    .withColumn(
        "lag_4w_max_kw",
        F.greatest(
            F.col("lag_7d_kw"),
            F.col("lag_14d_kw"),
            F.col("lag_21d_kw"),
            F.col("lag_28d_kw"),
        ),
    )
    .withColumn(
        "lag_4w_range_kw",
        (F.col("lag_4w_max_kw") - F.col("lag_4w_min_kw")).cast("double"),
    )
    .withColumn(
        "lag_cv_4w",
        F.when(
            (lag_cnt >= 2) & (lag_sum / lag_cnt > 0),
            F.col("lag_4w_std_kw") / (lag_sum / lag_cnt),
        ).otherwise(F.lit(None).cast("double")),
    )
)

# COMMAND ----------
# ── 4. Exogenous forecasts + pct-change ──────────────────────────────────────


def _load_forecast_with_change(table: str, alias: str):
    w = Window.orderBy("hour_local")
    return (
        spark.table(table)
        .select(
            F.date_trunc("hour", F.col("datetime_local")).alias("hour_local"),
            F.col("value").cast("double").alias(alias),
        )
        .groupBy("hour_local")
        .agg(F.avg(alias).alias(alias))
        .withColumn("_prev", F.lag(alias, 1).over(w))
        .withColumn(
            f"{alias}_pct_change",
            F.when(
                F.col("_prev").isNotNull() & (F.col("_prev") != 0),
                (F.col(alias) - F.col("_prev")) / F.abs(F.col("_prev")),
            ).otherwise(F.lit(0.0)),
        )
        .drop("_prev")
    )


demand_df = _load_forecast_with_change(DEMAND_TABLE, "demand_forecast")
pv_df = _load_forecast_with_change(PV_TABLE, "pv_forecast")
wind_df = _load_forecast_with_change(WIND_TABLE, "wind_forecast")

base = base.withColumn("hour_local", F.date_trunc("hour", F.col("datetime_15min")))
frame = (
    base.join(demand_df, on="hour_local", how="left")
    .join(pv_df, on="hour_local", how="left")
    .join(wind_df, on="hour_local", how="left")
)

# ── 4b. Forecast interaction features ──────────────────────────────────────────
frame = (
    frame.withColumn("demand_x_lag7", F.col("demand_forecast") * F.col("lag_7d_kw"))
    .withColumn("pv_x_demand", F.col("pv_forecast") * F.col("demand_forecast"))
    .withColumn("wind_x_demand", F.col("wind_forecast") * F.col("demand_forecast"))
    .withColumn(
        "demand_ratio_7d",
        F.when(
            F.col("demand_forecast") > 0, F.col("lag_7d_kw") / F.col("demand_forecast")
        ).otherwise(F.lit(None).cast("double")),
    )
)

# COMMAND ----------
# ── 5. Calendar + DST features (via pandas lookup) ───────────────────────────

bounds = frame.select(
    F.min("datetime_15min").alias("min_ts"),
    F.max("datetime_15min").alias("max_ts"),
).collect()[0]

cal_pdf = build_calendar_lookup(bounds["min_ts"], bounds["max_ts"])
time_pdf = build_time_lookup(
    frame.select("datetime_15min")
    .orderBy("datetime_15min")
    .toPandas()["datetime_15min"]
)

cal_df = spark.createDataFrame(cal_pdf).dropDuplicates(["date_local"])
time_df = spark.createDataFrame(time_pdf).dropDuplicates(["datetime_15min"])

frame = (
    frame.join(
        cal_df,
        on=F.to_date(frame["datetime_15min"]) == cal_df["date_local"],
        how="left",
    )
    .drop(cal_df["date_local"])
    .join(time_df, on="datetime_15min", how="left")
)

# COMMAND ----------
# ── 6. Time/calendar columns + cyclical encodings ─────────────────────────────


def _cyc(df, source_col, period: float, prefix: str):
    angle = source_col * F.lit(2.0 * math.pi / period)
    return df.withColumn(f"{prefix}_sin", F.sin(angle)).withColumn(
        f"{prefix}_cos", F.cos(angle)
    )


weekday = ((F.dayofweek("datetime_15min") + 5) % 7).cast("int")
min_of_day = (F.hour("datetime_15min") * 60 + F.minute("datetime_15min")).cast("double")
hour_frac = (F.hour("datetime_15min") + F.minute("datetime_15min") / 60.0).cast(
    "double"
)
minute_frac = F.minute("datetime_15min").cast("double")
dom_zero = (F.dayofmonth("datetime_15min") - 1).cast("double")

frame = (
    frame.withColumn("date_local", F.to_date("datetime_15min"))
    .withColumn("hour", F.hour("datetime_15min").cast("int"))
    .withColumn("quarter_hour", (F.minute("datetime_15min") / 15).cast("int"))
    .withColumn("day_of_week", weekday)
    .withColumn("month", F.month("datetime_15min").cast("int"))
    .withColumn("week_of_year", F.weekofyear("datetime_15min").cast("int"))
    .withColumn("day_of_year", F.dayofyear("datetime_15min").cast("int"))
    .withColumn("day_of_month", F.dayofmonth("datetime_15min").cast("int"))
    .withColumn("is_weekend", F.when(weekday >= 5, 1).otherwise(0))
    .withColumn("is_holiday", F.coalesce(F.col("is_holiday"), F.lit(0)))
    .withColumn("is_bridge_day", F.coalesce(F.col("is_bridge_day"), F.lit(0)))
    .withColumn(
        "is_special_event_day", F.coalesce(F.col("is_special_event_day"), F.lit(0))
    )
    .withColumn(
        "is_pre_holiday", F.coalesce(F.col("is_pre_holiday"), F.lit(0)).cast("int")
    )
    .withColumn(
        "is_post_holiday", F.coalesce(F.col("is_post_holiday"), F.lit(0)).cast("int")
    )
    .withColumn("day_type", F.coalesce(F.col("day_type"), F.lit(0)).cast("int"))
    .withColumn("is_dst", F.coalesce(F.col("is_dst"), F.lit(0)).cast("int"))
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
        (min_of_day - F.col("sunrise_minute_local")).cast("double"),
    )
    .withColumn(
        "minutes_from_sunset",
        (min_of_day - F.col("sunset_minute_local")).cast("double"),
    )
    .drop("sunrise_minute_local", "sunset_minute_local")
    .withColumn(
        "quarter_hour_of_day", (F.col("hour") * 4 + F.col("quarter_hour")).cast("int")
    )
    .withColumn(
        "slot_index_of_day", (F.col("hour") * 4 + F.col("quarter_hour") + 1).cast("int")
    )
    .withColumn(
        "quarter_hour_of_week",
        (F.col("day_of_week") * 96 + F.col("quarter_hour_of_day")).cast("int"),
    )
    .withColumn(
        "days_since_holiday",
        F.coalesce(F.col("days_since_holiday"), F.lit(999)).cast("double"),
    )
    .withColumn(
        "days_until_holiday",
        F.coalesce(F.col("days_until_holiday"), F.lit(999)).cast("double"),
    )
)

frame = _cyc(frame, hour_frac, 24.0, "hour")
frame = _cyc(frame, F.col("day_of_week"), 7.0, "dow")
frame = _cyc(frame, (F.col("month") - 1), 12.0, "month")
frame = _cyc(frame, minute_frac, 60.0, "minute")
frame = _cyc(frame, dom_zero, 31.0, "dom")

# Day-of-year Fourier: 2 harmonics capture annual seasonality smoothly.
# These are more informative than raw day_of_year for seasonal patterns.
doy_angle_base = F.col("day_of_year") / F.lit(365.25) * F.lit(2.0 * math.pi)
frame = (
    frame.withColumn("doy_sin_1", F.sin(doy_angle_base))
    .withColumn("doy_cos_1", F.cos(doy_angle_base))
    .withColumn("doy_sin_2", F.sin(doy_angle_base * F.lit(2.0)))
    .withColumn("doy_cos_2", F.cos(doy_angle_base * F.lit(2.0)))
)

# Portfolio share of system demand — captures seasonal scale without temperature data.
# lag_7d / demand_forecast is relatively stable across seasons (both rise in summer).
# These are the most important features for cross-season generalisation.
doy = F.dayofyear("datetime_15min")
frame = (
    frame.withColumn(
        "portfolio_share_7d",
        F.when(
            F.col("demand_forecast").isNotNull() & (F.col("demand_forecast") > 0),
            F.col("lag_7d_kw") / F.col("demand_forecast"),
        ).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "portfolio_share_28d",
        F.when(
            F.col("demand_forecast").isNotNull() & (F.col("demand_forecast") > 0),
            F.col("lag_28d_kw") / F.col("demand_forecast"),
        ).otherwise(F.lit(None).cast("double")),
    )
    .withColumn(
        "portfolio_share_mean",
        F.when(
            F.col("demand_forecast").isNotNull() & (F.col("demand_forecast") > 0),
            F.col("hist_slot_mean_kw") / F.col("demand_forecast"),
        ).otherwise(F.lit(None).cast("double")),
    )
    # Hot season flag: roughly May–Sep in Spain (days 121–273)
    .withColumn(
        "is_hot_season",
        F.when((doy >= 121) & (doy <= 273), F.lit(1)).otherwise(F.lit(0)).cast("int"),
    )
    # Cooling proxy: daylight_minutes deviation from annual mean (~727 min)
    .withColumn(
        "daylight_excess_min", (F.col("daylight_minutes") - F.lit(727.0)).cast("double")
    )
)

frame = frame.orderBy("datetime_15min")

# COMMAND ----------
# ── 7. Weather enrichment (schema-adaptive) ───────────────────────────────────
# Auto-discovers the timestamp column and all numeric columns.
# Spatially-indexed tables (lat/lon grid) are averaged across all grid points.
# Known actual columns: datetime, wind_u_100m, wind_v_100m, latitude, longitude, spatial_ref

try:
    raw_weather = spark.table(WEATHER_TABLE)
    w_cols = {f.name: f.dataType.simpleString() for f in raw_weather.schema.fields}
    print(f"Weather schema: {w_cols}")

    # Find the timestamp column (try common names)
    ts_col = next(
        (
            c
            for c in ["datetime_local", "datetime_utc", "datetime", "timestamp", "time"]
            if c in w_cols
        ),
        None,
    )
    if ts_col is None:
        raise ValueError(f"No timestamp column found. Columns: {list(w_cols)}")

    # Spatial/non-feature columns to drop from aggregation
    NON_FEATURE = {
        ts_col,
        "latitude",
        "longitude",
        "lat",
        "lon",
        "spatial_ref",
        "station_id",
        "region",
        "country",
    }

    # All numeric columns that are not spatial metadata → weather features
    numeric_weather_cols = [
        c
        for c, dtype in w_cols.items()
        if c not in NON_FEATURE
        and dtype in ("double", "float", "int", "bigint", "decimal")
    ]
    print(f"Weather numeric cols: {numeric_weather_cols}")

    # Alias each numeric column with "weather_" prefix, compute wind speed if components available
    select_exprs = [F.date_trunc("hour", F.col(ts_col)).alias("hour_local")]
    for c in numeric_weather_cols:
        select_exprs.append(F.col(c).cast("double").alias(f"weather_{c}"))

    weather_agg = (
        raw_weather.select(*select_exprs)
        .groupBy("hour_local")
        .agg(
            *[F.avg(f"weather_{c}").alias(f"weather_{c}") for c in numeric_weather_cols]
        )
    )

    # Derive wind speed from U/V components if not already present
    wu = "weather_wind_u_100m"
    wv = "weather_wind_v_100m"
    if wu in [f.name for f in weather_agg.schema.fields] and wv in [
        f.name for f in weather_agg.schema.fields
    ]:
        weather_agg = weather_agg.withColumn(
            "weather_wind_speed_100m",
            F.sqrt(F.col(wu) ** 2 + F.col(wv) ** 2),
        )
        print("Derived weather_wind_speed_100m from U/V components.")

    frame = frame.join(weather_agg, on="hour_local", how="left")
    print(
        f"Weather features joined: {[f.name for f in weather_agg.schema.fields if f.name != 'hour_local']}"
    )

    # ── Post-join wind feature engineering ──────────────────────────────────
    # Wind direction is a temperature proxy for Spain:
    #   Northerly (v < 0)  → cold continental/Arctic air   → high heating demand
    #   Southerly (v > 0)  → warm African/Mediterranean air → high cooling demand
    #   Westerly  (u < 0)  → Atlantic maritime, mild and wet
    #   Easterly  (u > 0)  → dry continental, warm in summer / cold in winter
    weather_cols_present = {f.name for f in frame.schema.fields}

    if (
        "weather_wind_u_100m" in weather_cols_present
        and "weather_wind_v_100m" in weather_cols_present
    ):
        eps = F.lit(1e-3)
        speed = (
            F.col("weather_wind_speed_100m")
            if "weather_wind_speed_100m" in weather_cols_present
            else F.sqrt(
                F.col("weather_wind_u_100m") ** 2 + F.col("weather_wind_v_100m") ** 2
            )
        )

        frame = (
            frame
            # Unit-vector wind direction (meteorological convention)
            .withColumn(
                "weather_wind_dir_sin", -F.col("weather_wind_v_100m") / (speed + eps)
            )
            .withColumn(
                "weather_wind_dir_cos", -F.col("weather_wind_u_100m") / (speed + eps)
            )
            # Northerly component: positive value = cold air advection into Spain
            .withColumn(
                "weather_cold_wind",
                F.when(
                    F.col("weather_wind_v_100m") < 0,
                    F.abs(F.col("weather_wind_v_100m")),
                ).otherwise(F.lit(0.0)),
            )
            # Southerly component: positive value = warm air advection
            .withColumn(
                "weather_warm_wind",
                F.when(
                    F.col("weather_wind_v_100m") > 0, F.col("weather_wind_v_100m")
                ).otherwise(F.lit(0.0)),
            )
            # Season-signed wind effect: +speed in winter → more heating demand,
            #                            +speed in summer → more cooling demand
            .withColumn(
                "weather_wind_season_effect",
                (speed)
                * (F.col("is_hot_season").cast("double") * F.lit(2.0) - F.lit(1.0)),
            )
            # Cold-wind × heating-season interaction
            .withColumn(
                "weather_cold_wind_heating",
                F.col("weather_cold_wind")
                * (F.lit(1.0) - F.col("is_hot_season").cast("double")),
            )
            # Warm-wind × cooling-season interaction
            .withColumn(
                "weather_warm_wind_cooling",
                F.col("weather_warm_wind") * F.col("is_hot_season").cast("double"),
            )
            # Wind power proxy (squared speed ∝ kinetic energy)
            .withColumn("weather_wind_power", speed**2)
        )
        print("Wind direction and seasonal interaction features derived.")

except Exception as exc:
    print(f"Weather join skipped ({type(exc).__name__}): {exc}")

# COMMAND ----------
# ── 8. Macro enrichment (schema-adaptive) ────────────────────────────────────
# Auto-discovers the date column and all numeric columns.
# Known actual columns include: date, eurusd, wti_close_usd, wti_close_eur, is_holiday, ...

try:
    raw_macro = spark.table(MACRO_TABLE)
    m_cols = {f.name: f.dataType.simpleString() for f in raw_macro.schema.fields}
    print(f"Macro schema: {m_cols}")

    # Find date column
    date_col = next(
        (c for c in ["date", "date_local", "datetime", "timestamp"] if c in m_cols),
        None,
    )
    if date_col is None:
        raise ValueError(f"No date column found. Columns: {list(m_cols)}")

    NON_FEATURE_MACRO = {date_col, "date_local"}
    numeric_macro_cols = [
        c
        for c, dtype in m_cols.items()
        if c not in NON_FEATURE_MACRO
        and dtype in ("double", "float", "int", "bigint", "decimal", "boolean")
    ]
    print(f"Macro numeric cols: {numeric_macro_cols}")

    select_exprs = [F.to_date(F.col(date_col)).alias("date_local")]
    for c in numeric_macro_cols:
        select_exprs.append(F.col(c).cast("double").alias(f"macro_{c}"))

    macro_df = raw_macro.select(*select_exprs).dropDuplicates(["date_local"])
    frame = frame.join(macro_df, on="date_local", how="left")
    print(f"Macro features joined: {[f'macro_{c}' for c in numeric_macro_cols]}")

except Exception as exc:
    print(f"Macro join skipped ({type(exc).__name__}): {exc}")

# COMMAND ----------
# ── 9. Write feature table ────────────────────────────────────────────────────

spark.sql("CREATE SCHEMA IF NOT EXISTS datathon.ex_yu")

(
    frame.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_TABLE)
)
print(f"Written: {OUTPUT_TABLE}")

# COMMAND ----------
# ── 10. Sanity check ─────────────────────────────────────────────────────────

check = spark.table(OUTPUT_TABLE)
n = check.count()
tr = check.agg(
    F.min("datetime_15min").alias("min_ts"),
    F.max("datetime_15min").alias("max_ts"),
).collect()[0]

print(f"Rows      : {n:,}")
print(f"Time range: {tr['min_ts']} → {tr['max_ts']}")

CORE_FEATURES = [
    "lag_1d_kw",
    "lag_7d_kw",
    "lag_28d_kw",
    "rolling_24h_kw",
    "rolling_7d_kw",
    "hist_slot_mean_kw",
    "demand_forecast",
    "pv_forecast",
    "wind_forecast",
    "demand_forecast_pct_change",
    "slot_index_of_day",
    "hour_sin",
    "minute_sin",
    "dom_sin",
]
null_counts = (
    check.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in CORE_FEATURES])
    .toPandas()
    .T.rename(columns={0: "nulls"})
)
print("\nNull counts (core features):")
print(null_counts)
