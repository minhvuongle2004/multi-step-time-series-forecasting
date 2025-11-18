"""
Pipeline helpers để xây dựng dataset dự báo lượng mưa 72h.

- Đọc toàn bộ file JSON thô tải từ Open-Meteo.
- Chuẩn hoá cột đo lường, thêm các đặc trưng thời gian + mưa.
- Trả về DataFrame sạch, sẵn sàng dùng cho notebook huấn luyện.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


HPA_TO_INHG = 0.0295299830714
METERS_TO_MILES = 0.000621371
DEGREES_TO_RADIANS = np.pi / 180.0

ROLLING_WINDOWS = [3, 6, 12, 24]

RENAME_MAP = {
    "time": "obs_timestamp",
    "temperature_2m": "temp",
    "dewpoint_2m": "dewPt",
    "relativehumidity_2m": "rh",
    "pressure_msl": "pressure",
    "visibility": "vis",
    "cloudcover": "clds",
    "windspeed_10m": "wspd",
    "winddirection_10m": "wdir",
    "apparent_temperature": "app_temp",
    "precipitation": "precip",
    "rain": "rain",
    "snowfall": "snowfall",
    "precipitation_probability": "precip_prob",
}

NUMERIC_COLUMNS = [
    "temp",
    "dewPt",
    "pressure",
    "vis",
    "wspd",
    "wdir",
    "app_temp",
    "precip",
    "rain",
    "snowfall",
    "precip_prob",
]


def load_hourly_files(data_dir: Path) -> pd.DataFrame:
    """Gộp toàn bộ file json trong thư mục `data_dir` thành một DataFrame."""
    frames: List[pd.DataFrame] = []
    for path in sorted(data_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        hourly = payload.get("hourly")
        if not hourly:
            continue
        frame = pd.DataFrame(hourly)
        frame.rename(columns=RENAME_MAP, inplace=True)
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"Không tìm thấy JSON nào trong {data_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["obs_timestamp"] = pd.to_datetime(df["obs_timestamp"])
    df.sort_values("obs_timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def convert_units(df: pd.DataFrame) -> pd.DataFrame:
    """Đưa tất cả về mm, inHg, miles... phù hợp."""
    if "vis" in df.columns:
        df["vis"] = df["vis"] * METERS_TO_MILES
    if "pressure" in df.columns:
        df["pressure"] = df["pressure"] * HPA_TO_INHG
    return df


def clamp_and_fill(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["precip_prob"].fillna(method="ffill", inplace=True)
    df["precip_prob"].fillna(0, inplace=True)
    df["precip_prob"] = df["precip_prob"].clip(lower=0, upper=100)

    df["vis"].fillna(10, inplace=True)
    df["rain"] = df["rain"].fillna(0).clip(lower=0)
    df["precip"] = df["precip"].fillna(0).clip(lower=0)
    df["snowfall"] = df["snowfall"].fillna(0).clip(lower=0)
    return df


def cloudcover_to_code(value: float) -> Optional[str]:
    if pd.isna(value):
        return np.nan
    value = float(value)
    if value <= 6:
        return "SKC"
    if value <= 25:
        return "FEW"
    if value <= 50:
        return "SCT"
    if value <= 75:
        return "BKN"
    return "OVC"


def clds_to_ordinal(code: str) -> float:
    mapping = {"SKC": 0, "CLR": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 5}
    if pd.isna(code):
        return np.nan
    return mapping.get(code, np.nan)


def degrees_to_cardinal(deg: float) -> str:
    dirs = [
        "N",
        "NNE",
        "NE",
        "ENE",
        "E",
        "ESE",
        "SE",
        "SSE",
        "S",
        "SSW",
        "SW",
        "WSW",
        "W",
        "WNW",
        "NW",
        "NNW",
    ]
    idx = int((deg / 22.5) + 0.5) % 16
    return dirs[idx]


def derive_wdir_cardinal(wdir: float, wspd: float) -> Optional[str]:
    if pd.isna(wdir):
        return np.nan
    if pd.notnull(wspd) and abs(wspd) < 0.5:
        return "CALM"
    return degrees_to_cardinal(wdir)


def calculate_heat_index(temp_f: float, rh: float) -> float:
    if pd.isna(temp_f) or pd.isna(rh):
        return np.nan
    if temp_f < 80 or rh < 40:
        return temp_f
    T = temp_f
    R = rh
    hi = (
        -42.379
        + 2.04901523 * T
        + 10.14333127 * R
        - 0.22475541 * T * R
        - 0.00683783 * T * T
        - 0.05481717 * R * R
        + 0.00122874 * T * T * R
        + 0.00085282 * T * R * R
        - 0.00000199 * T * T * R * R
    )
    if R < 13 and 80 <= T <= 112:
        hi -= ((13 - R) / 4) * np.sqrt((17 - abs(T - 95.0)) / 17)
    elif R > 85 and 80 <= T <= 87:
        hi += ((R - 85) / 10) * ((87 - T) / 5)
    return hi


def calculate_wind_chill(temp_f: float, wind_speed_mph: float) -> float:
    if pd.isna(temp_f) or pd.isna(wind_speed_mph):
        return np.nan
    if temp_f > 50 or wind_speed_mph < 3:
        return temp_f
    return (
        35.74
        + 0.6215 * temp_f
        - 35.75 * (wind_speed_mph ** 0.16)
        + 0.4275 * temp_f * (wind_speed_mph ** 0.16)
    )


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["clds_code"] = df["clds"].apply(cloudcover_to_code)
    df["clds_ordinal"] = df["clds_code"].apply(clds_to_ordinal)
    df["wdir_cardinal"] = df.apply(
        lambda row: derive_wdir_cardinal(row["wdir"], row["wspd"]), axis=1
    )
    df["wdir_degree"] = df["wdir"]
    df["heat_index"] = df.apply(
        lambda row: calculate_heat_index(row["temp"], row["rh"]), axis=1
    )
    df["wc"] = df.apply(
        lambda row: calculate_wind_chill(row["temp"], row["wspd"]), axis=1
    )

    df["obs_timestamp"] = pd.to_datetime(df["obs_timestamp"])
    df.sort_values("obs_timestamp", inplace=True)
    timestamp_s = df["obs_timestamp"].astype(np.int64) // 10**9
    day = 24 * 60 * 60
    year = int(365.2425 * day)
    df["day_sin"] = np.sin(timestamp_s * (2 * np.pi / day))
    df["day_cos"] = np.cos(timestamp_s * (2 * np.pi / day))
    df["year_sin"] = np.sin(timestamp_s * (2 * np.pi / year))
    df["year_cos"] = np.cos(timestamp_s * (2 * np.pi / year))

    df["wdir_sin"] = np.sin(df["wdir_degree"] * DEGREES_TO_RADIANS)
    df["wdir_cos"] = np.cos(df["wdir_degree"] * DEGREES_TO_RADIANS)

    df["precip_prob_norm"] = df["precip_prob"] / 100.0
    df["rain_flag"] = (df["rain"] > 0).astype(int)
    for window in ROLLING_WINDOWS:
        df[f"rain_sum_{window}h"] = (
            df["rain"].rolling(window=window, min_periods=1).sum()
        )
        df[f"precip_sum_{window}h"] = (
            df["precip"].rolling(window=window, min_periods=1).sum()
        )
    df["snow_sum_24h"] = df["snowfall"].rolling(window=24, min_periods=1).sum()
    return df


def preprocess_rain_dataset(data_dir: Path) -> pd.DataFrame:
    df = load_hourly_files(data_dir)
    df = convert_units(df)
    df = clamp_and_fill(df)
    df.interpolate(method="linear", inplace=True)
    df = add_engineered_columns(df)
    df.dropna(inplace=True)
    return df


def export_processed_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)






