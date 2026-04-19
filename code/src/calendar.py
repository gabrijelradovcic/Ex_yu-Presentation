from __future__ import annotations

import math
from zoneinfo import ZoneInfo

import holidays
import pandas as pd

from datathon_axpo.config import ProjectConfig

DAY_TYPE_WEEKDAY = 0
DAY_TYPE_WEEKEND = 1
DAY_TYPE_HOLIDAY = 2
DAY_TYPE_BRIDGE_DAY = 3
DAY_TYPE_SPECIAL_EVENT = 4
MARKET_TIMEZONE = ZoneInfo("Europe/Madrid")
SOLAR_LATITUDE_DEGREES = 40.4168
SOLAR_LONGITUDE_DEGREES = -3.7038
SPAIN_HOLIDAY_COUNTRY_CODE = "ES"


def _calendar_day_length_minutes(day: pd.Timestamp) -> int:
    start = pd.Timestamp(day.date()).tz_localize(MARKET_TIMEZONE)
    end = (pd.Timestamp(day.date()) + pd.Timedelta(days=1)).tz_localize(MARKET_TIMEZONE)
    return int((end.tz_convert("UTC") - start.tz_convert("UTC")).total_seconds() / 60.0)


def _daylight_profile_minutes(day: pd.Timestamp, utc_offset_hours: float) -> tuple[float, float, float]:
    gamma = 2.0 * math.pi * (day.dayofyear - 1) / 365.0
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    latitude = math.radians(SOLAR_LATITUDE_DEGREES)
    cos_hour_angle = (
        math.cos(math.radians(90.833)) / (math.cos(latitude) * math.cos(declination))
        - math.tan(latitude) * math.tan(declination)
    )
    hour_angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_hour_angle))))
    solar_noon = 720.0 - 4.0 * SOLAR_LONGITUDE_DEGREES - equation_of_time + utc_offset_hours * 60.0
    sunrise = solar_noon - 4.0 * hour_angle
    sunset = solar_noon + 4.0 * hour_angle
    return sunset - sunrise, sunrise, sunset


def build_calendar_lookup(start_date, end_date) -> pd.DataFrame:
    """Build date-level features from Spain national holidays and repo event dates."""
    start = pd.Timestamp(start_date).normalize() - pd.Timedelta(days=35)
    end = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=35)
    days = pd.date_range(start, end, freq="D")

    spain_holidays = holidays.country_holidays(
        SPAIN_HOLIDAY_COUNTRY_CODE,
        years=sorted({d.year for d in days}),
    )
    special_event_days = {
        pd.Timestamp(day).date() for day in ProjectConfig.load().special_event_dates
    }

    rows = []
    for day in days:
        date_value = day.date()
        rows.append(
            {
                "date_local": date_value,
                "is_holiday": int(date_value in spain_holidays),
                "is_special_event_day": int(date_value in special_event_days),
            }
        )

    pdf = pd.DataFrame(rows)

    holiday_like = (
        pdf["is_holiday"].astype(bool) | pdf["is_special_event_day"].astype(bool)
    )
    weekday = pd.to_datetime(pdf["date_local"]).dt.weekday
    prev_holiday = holiday_like.shift(1, fill_value=False)
    next_holiday = holiday_like.shift(-1, fill_value=False)

    pdf["is_bridge_day"] = (
        (~holiday_like)
        & (weekday < 5)
        & (
            ((weekday == 0) & prev_holiday)
            | ((weekday == 4) & next_holiday)
            | ((weekday.isin([1, 2, 3])) & (prev_holiday | next_holiday))
        )
    ).astype(int)
    pdf["is_pre_holiday"] = ((~holiday_like) & next_holiday).astype(int)
    pdf["is_post_holiday"] = ((~holiday_like) & prev_holiday).astype(int)
    pdf["day_type"] = DAY_TYPE_WEEKDAY
    pdf.loc[weekday >= 5, "day_type"] = DAY_TYPE_WEEKEND
    pdf.loc[pdf["is_holiday"] == 1, "day_type"] = DAY_TYPE_HOLIDAY
    pdf.loc[pdf["is_bridge_day"] == 1, "day_type"] = DAY_TYPE_BRIDGE_DAY
    pdf.loc[pdf["is_special_event_day"] == 1, "day_type"] = DAY_TYPE_SPECIAL_EVENT

    midday_offsets = [
        (
            pd.Timestamp(day.date())
            .replace(hour=12)
            .tz_localize(MARKET_TIMEZONE)
            .utcoffset()
            .total_seconds()
            / 3600.0
        )
        for day in days
    ]
    day_lengths = [_calendar_day_length_minutes(day) for day in days]
    solar_profile = [
        _daylight_profile_minutes(day, utc_offset_hours=offset)
        for day, offset in zip(days, midday_offsets, strict=True)
    ]
    pdf["is_dst_transition_day"] = [int(minutes != 1440) for minutes in day_lengths]
    pdf["day_has_23h"] = [int(minutes == 23 * 60) for minutes in day_lengths]
    pdf["day_has_25h"] = [int(minutes == 25 * 60) for minutes in day_lengths]
    pdf["daylight_minutes"] = [round(values[0], 3) for values in solar_profile]
    pdf["sunrise_minute_local"] = [round(values[1], 3) for values in solar_profile]
    pdf["sunset_minute_local"] = [round(values[2], 3) for values in solar_profile]

    return pdf


def build_time_lookup(timestamps: pd.Series | pd.Index | list[object]) -> pd.DataFrame:
    datetimes = pd.Series(pd.to_datetime(timestamps)).drop_duplicates().sort_values().reset_index(drop=True)
    localized = datetimes.dt.tz_localize(MARKET_TIMEZONE, ambiguous=False, nonexistent="NaT")
    return pd.DataFrame(
        {
            "datetime_15min": datetimes,
            "is_dst": localized.map(
                lambda value: int(value.dst() != pd.Timedelta(0)) if pd.notna(value) else 0
            ),
            "utc_offset_hours": localized.map(
                lambda value: value.utcoffset().total_seconds() / 3600.0 if pd.notna(value) else None
            ),
        }
    )
