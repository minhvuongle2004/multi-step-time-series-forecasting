from flask import Flask, request
import tensorflow as tf
from datetime import datetime, timedelta
import logging 
import requests
import requests_cache
import pandas as pd
import json
import numpy as np
import pickle
import math
import pytz

from flask_cors import CORS, cross_origin


session = requests_cache.CachedSession('requests-cache')

app = Flask(__name__)
cors = CORS(app)
app.config['CORS_HEADERS'] = 'Content-Type'

app.logger.setLevel(logging.INFO)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
TIMEZONE = "Asia/Ho_Chi_Minh"
LATITUDE = 21.0285
LONGITUDE = 105.8542
BASE_URL = "https://archive-api.open-meteo.com/v1/era5"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ",".join([
    "temperature_2m",
    "relativehumidity_2m",
    "dewpoint_2m",
    "pressure_msl",
    "visibility",
    "cloudcover",
    "windspeed_10m",
    "winddirection_10m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "precipitation_probability"
])
HPA_TO_INHG = 0.0295299830714
METERS_TO_MILES = 0.000621371
model = tf.keras.models.load_model('/app/model', compile=False)

scaler = pickle.load(open('./model/scaler.pkl','rb'))

# Load rain model and scaler
try:
    rain_model = tf.keras.models.load_model('/app/model/rain/saved_model', compile=False)
    rain_scaler_data = pickle.load(open('./model/rain_scaler.pkl','rb'))
    rain_scaler_means = rain_scaler_data['feature_means']
    rain_scaler_stds = rain_scaler_data['feature_stds']
    rain_feature_columns = rain_scaler_data['feature_columns']
    RAIN_OUTPUT_LENGTH = rain_scaler_data['output_length']
    app.logger.info("Rain model loaded successfully")
except Exception as e:
    app.logger.warning(f"Could not load rain model: {e}. Rain predictions will be disabled.")
    rain_model = None
    rain_scaler_means = None
    rain_scaler_stds = None
    rain_feature_columns = None
    RAIN_OUTPUT_LENGTH = 72
cols_to_scale = ["pressure", "wspd","heat_index","dewPt", "rh",	"vis", "wc", "wdir_degree", "clds_ordinal",
             "day_sin", "day_cos", "year_sin", "year_cos", "wdir_sin", "wdir_cos"]
MODEL_FEATURE_COLUMNS = ["temp"] + cols_to_scale
PRECIP_BASE_COLUMNS = ["precip", "rain", "snowfall", "precip_prob"]
PRECIP_ROLLING_WINDOWS = [3, 6, 12, 24]

def get_NaN_counts(df):    
    nan_counts = df.isna().sum()
    return pd.concat([nan_counts, ((nan_counts/len(df))*100).round(2)], 
                     axis=1, 
                     keys=["NaN count", "Percentage"])

def cloudcover_to_code(value):
  if pd.isnull(value):
    return np.NaN
  if value <= 6:
    return "SKC"
  if value <= 25:
    return "FEW"
  if value <= 50:
    return "SCT"
  if value <= 75:
    return "BKN"
  return "OVC"


def clds_to_ordinal(row):
  mapping = {
      "SKC": 0,
      "CLR": 0,
      "FEW": 1,
      "SCT": 2,
      "BKN": 3,
      "OVC": 4,
      "VV": 5
  }
  clds = row["clds"]
  if pd.isnull(clds):
      return np.NaN 
  return mapping[clds]

def clean_wspd(row):
  if row["wdir_cardinal"] == "CALM":
    return 0
  return row["wspd"]

def restrict_wspd(row):
  if row["wspd"] < 0:
    return 0
  return row["wspd"]

def restrict_rh(row):
  if row["rh"] < 0:
    return 0
  if row["rh"] > 100:
    return 100
  return row["rh"]

def clean_wdir(row):
  if row["wdir_cardinal"] == "CALM":
    return 0
  return row["wdir"]

def degrees_to_cardinal(deg):
    if pd.isnull(deg):
        return np.NaN
    dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
            'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
    idx = int((deg / 22.5) + 0.5) % 16
    return dirs[idx]


def wdir_cardinal_to_deg(row):
    wdir = row["wdir"]
    if not pd.isnull(wdir):
      return wdir 
    cardinal_directions = {
        'N': 0,
        'NNE': 22.5,
        'NE': 45,
        'ENE': 67.5,
        'E': 90,
        'ESE': 112.5,
        'SE': 135,
        'SSE': 157.5,
        'S': 180,
        'SSW': 202.5,
        'SW': 225,
        'WSW': 247.5,
        'W': 270,
        'WNW': 292.5,
        'NW': 315,
        'NNW': 337.5,
        'CALM': 0,
        'VAR': -1
    }
    wdir_cardinal = row["wdir_cardinal"]
   
    return cardinal_directions[wdir_cardinal] if wdir_cardinal in cardinal_directions else np.NaN

def derive_wdir_cardinal(wdir, wspd):
    if pd.isnull(wdir):
        return np.NaN
    if pd.notnull(wspd) and abs(wspd) < 0.5:
        return "CALM"
    return degrees_to_cardinal(wdir)


def add_precipitation_features(_df):
  for col in ["precip", "rain", "snowfall"]:
    if col not in _df.columns:
      _df[col] = 0.0
    _df[col] = _df[col].fillna(0).clip(lower=0)

  if "precip_prob" not in _df.columns:
    _df["precip_prob"] = 0.0
  _df["precip_prob"] = _df["precip_prob"].fillna(method="ffill")
  _df["precip_prob"] = _df["precip_prob"].fillna(0).clip(lower=0, upper=100)
  _df["precip_prob_norm"] = _df["precip_prob"] / 100.0

  _df["rain_flag"] = (_df["rain"] > 0).astype(int)
  for window in PRECIP_ROLLING_WINDOWS:
    _df[f"rain_sum_{window}h"] = _df["rain"].rolling(window=window, min_periods=1).sum()
    _df[f"precip_sum_{window}h"] = _df["precip"].rolling(window=window, min_periods=1).sum()
  _df["snow_sum_24h"] = _df["snowfall"].rolling(window=24, min_periods=1).sum()
  return _df


def calculate_heat_index(temp_f, rh):
  if pd.isnull(temp_f) or pd.isnull(rh):
    return np.NaN
  if temp_f < 80 or rh < 40:
    return temp_f
  T = temp_f
  R = rh
  hi = (-42.379 + 2.04901523 * T + 10.14333127 * R
        - 0.22475541 * T * R - 0.00683783 * T * T
        - 0.05481717 * R * R + 0.00122874 * T * T * R
        + 0.00085282 * T * R * R - 0.00000199 * T * T * R * R)
  if R < 13 and 80 <= T <= 112:
    hi -= ((13 - R) / 4) * math.sqrt((17 - abs(T - 95.)) / 17)
  elif R > 85 and 80 <= T <= 87:
    hi += ((R - 85) / 10) * ((87 - T) / 5)
  return hi


def calculate_wind_chill(temp_f, wind_speed_mph):
  if pd.isnull(temp_f) or pd.isnull(wind_speed_mph):
    return np.NaN
  if temp_f > 50 or wind_speed_mph < 3:
    return temp_f
  return (35.74 + 0.6215 * temp_f - 35.75 * (wind_speed_mph ** 0.16)
          + 0.4275 * temp_f * (wind_speed_mph ** 0.16))


def prepare_dataframe(_df, start_timestamp, end_timestamp, include_precip_features=False):
  dates_df = pd.DataFrame()
  dates_df["obs_timestamp"] = pd.date_range(start_timestamp, end_timestamp, freq="H")

  _df = dates_df.merge(_df, how='left', on='obs_timestamp')
  _df = _df.astype(
      {
          'temp': 'float',
          'pressure': 'float',
          'wspd': 'float',
          'heat_index': 'float'
      },
  )

  _df["wdir_cardinal"].fillna(method="bfill", inplace=True)
  _df["wdir_degree"] = _df.apply(wdir_cardinal_to_deg, axis=1)
  _df["clds_ordinal"] = _df.apply(clds_to_ordinal, axis=1)
  _df["temp"].interpolate("polynomial", order=2, inplace=True)
  _df["pressure"].interpolate("polynomial", order=2, inplace=True)
  _df["heat_index"].interpolate("polynomial", order=2, inplace=True)
  _df["wdir"].fillna(method="bfill", inplace=True)
  _df["wdir"] = _df.apply(clean_wdir, axis=1)
  _df["wspd"] = _df.apply(clean_wspd, axis=1)
  _df["wspd"].interpolate("polynomial", order=2, inplace=True)
  _df["wspd"] = _df.apply(restrict_wspd, axis=1)
  _df["clds"].fillna(method="bfill", inplace=True)
  _df["clds_ordinal"].interpolate("linear", inplace=True)
  _df["dewPt"].interpolate("polynomial", order=2, inplace=True)
  _df["rh"].interpolate("polynomial", order=2, inplace=True)
  _df["rh"] = _df.apply(restrict_rh, axis=1)
  _df["wc"].interpolate("polynomial", order=2, inplace=True)
  _df["vis"].fillna(method="bfill", inplace=True)
  _df["vis"].fillna(10, inplace=True)
  _df.drop(["wdir", "wdir_cardinal", "clds"], axis=1, inplace=True)

  # Fill NaN for precipitation columns if they exist (before dropna)
  if include_precip_features:
    for col in ["precip", "rain", "snowfall"]:
      if col in _df.columns:
        _df[col] = _df[col].fillna(0.0)
    if "precip_prob" in _df.columns:
      _df["precip_prob"] = _df["precip_prob"].fillna(0.0)

  # Only drop rows where essential columns are NaN (not precipitation)
  essential_cols = ["temp", "pressure", "wspd", "heat_index", "dewPt", "rh", "vis", "wc", "wdir_degree", "clds_ordinal"]
  _df = _df.dropna(subset=essential_cols)

  _df = _df.sort_values(by=['obs_timestamp'])
  date_time = _df.pop('obs_timestamp')
  timestamp_s = date_time.map(pd.Timestamp.timestamp)
  day = 24*60*60
  year = (365.2425)*day
  
  _df['day_sin'] = np.sin(timestamp_s * (2 * np.pi / day))
  _df['day_cos'] = np.cos(timestamp_s * (2 * np.pi / day))
  _df['year_sin'] = np.sin(timestamp_s * (2 * np.pi / year))
  _df['year_cos'] = np.cos(timestamp_s * (2 * np.pi / year))
  _df['wdir_sin'] = np.sin(_df["wdir_degree"])
  _df['wdir_cos'] = np.cos(_df["wdir_degree"])

  if include_precip_features:
    _df = add_precipitation_features(_df)
  else:
    drop_cols = [col for col in PRECIP_BASE_COLUMNS if col in _df.columns]
    if drop_cols:
      _df.drop(columns=drop_cols, inplace=True)

  return _df, date_time


def make_naive(dt_value):
    if isinstance(dt_value, datetime):
        tz_obj = pytz.timezone(TIMEZONE)
        if dt_value.tzinfo is None:
            localized = tz_obj.localize(dt_value)
        else:
            localized = dt_value.astimezone(tz_obj)
        return localized.replace(tzinfo=None)
    return dt_value


def fetch_hourly_dataframe(start_timestamp, end_timestamp, pad_before_days=1, pad_after_days=1, include_precip=False):
    start_timestamp_naive = make_naive(start_timestamp)
    end_timestamp_naive = make_naive(end_timestamp)
    
    # Base variables (always needed)
    # Note: visibility may not be available in archive API, so we'll try without it first
    base_vars = ",".join([
        "temperature_2m",
        "relativehumidity_2m",
        "dewpoint_2m",
        "pressure_msl",
        "cloudcover",
        "windspeed_10m",
        "winddirection_10m",
        "apparent_temperature"
    ])
    
    # Try to fetch base variables first
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": (start_timestamp_naive - timedelta(days=pad_before_days)).strftime("%Y-%m-%d"),
        "end_date": (end_timestamp_naive + timedelta(days=pad_after_days)).strftime("%Y-%m-%d"),
        "timezone": TIMEZONE,
        "hourly": base_vars,
        "temperature_unit": "fahrenheit",
        "windspeed_unit": "mph",
        "pressure_unit": "inchHg"
    }
    res = session.get(BASE_URL, params=params)
    res.raise_for_status()
    payload = res.json()
    hourly_units = payload.get("hourly_units", {})
    data = payload.get("hourly")
    if not data:
        raise ValueError("No hourly data returned from Open-Meteo")

    df = pd.DataFrame(data)
    df.rename(columns={
        "time": "obs_timestamp",
        "temperature_2m": "temp",
        "dewpoint_2m": "dewPt",
        "relativehumidity_2m": "rh",
        "pressure_msl": "pressure",
        "cloudcover": "clds",
        "windspeed_10m": "wspd",
        "winddirection_10m": "wdir"
    }, inplace=True)
    
    # Handle visibility separately (may not be in archive API)
    if "visibility" in df.columns:
        df.rename(columns={"visibility": "vis"}, inplace=True)
        vis_unit = hourly_units.get("visibility")
        if vis_unit == "m":
            df["vis"] = df["vis"] * METERS_TO_MILES
        elif vis_unit == "km":
            df["vis"] = df["vis"] * 0.621371
    else:
        # Set default visibility if not available
        df["vis"] = 10.0  # Default 10 miles

    df["obs_timestamp"] = pd.to_datetime(df["obs_timestamp"])
    df["obs_timestamp"] = df["obs_timestamp"].dt.tz_localize(None)
    df["pressure"] = df["pressure"] * (1 if hourly_units.get("pressure_msl") == "inHg" else HPA_TO_INHG)
    
    # Fetch precipitation data separately if needed
    if include_precip:
        try:
            precip_vars = "precipitation,rain,snowfall,precipitation_probability"
            precip_params = {
                "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "start_date": (start_timestamp_naive - timedelta(days=pad_before_days)).strftime("%Y-%m-%d"),
                "end_date": (end_timestamp_naive + timedelta(days=pad_after_days)).strftime("%Y-%m-%d"),
                "timezone": TIMEZONE,
                "hourly": precip_vars,
                "precipitation_unit": "mm"
            }
            precip_res = session.get(BASE_URL, params=precip_params)
            if precip_res.status_code == 200:
                precip_payload = precip_res.json()
                precip_data = precip_payload.get("hourly")
                if precip_data:
                    precip_df = pd.DataFrame(precip_data)
                    precip_df.rename(columns={
                        "time": "obs_timestamp",
                        "precipitation": "precip",
                        "rain": "rain",
                        "snowfall": "snowfall",
                        "precipitation_probability": "precip_prob"
                    }, inplace=True)
                    precip_df["obs_timestamp"] = pd.to_datetime(precip_df["obs_timestamp"])
                    precip_df["obs_timestamp"] = precip_df["obs_timestamp"].dt.tz_localize(None)
                    # Merge precipitation data
                    df = df.merge(precip_df[["obs_timestamp", "precip", "rain", "snowfall", "precip_prob"]], 
                                 on="obs_timestamp", how="left")
        except Exception as e:
            app.logger.warning(f"Could not fetch precipitation data: {e}. Using default values.")
    
    # Set default values for precipitation columns if not present
    for col in ["precip", "rain", "snowfall"]:
        if col not in df.columns:
            df[col] = 0.0
    if "precip_prob" not in df.columns:
        df["precip_prob"] = 0.0
    
    df["heat_index"] = df.apply(lambda row: calculate_heat_index(row["temp"], row["rh"]), axis=1)
    df["wc"] = df.apply(lambda row: calculate_wind_chill(row["temp"], row["wspd"]), axis=1)
    df["wdir_cardinal"] = df.apply(lambda row: derive_wdir_cardinal(row["wdir"], row["wspd"]), axis=1)
    df["clds"] = df["clds"].apply(cloudcover_to_code)
    df = df[(df["obs_timestamp"] >= start_timestamp_naive) & (df["obs_timestamp"] <= end_timestamp_naive)]
    return df


def map_data_to_dataframe(target_date, use_forecast=False, include_precip_features=False):
    tz = pytz.timezone(TIMEZONE)
    target_naive = make_naive(target_date)
    end_timestamp_naive = target_naive - timedelta(hours=1)
    start_timestamp_naive = end_timestamp_naive - timedelta(hours=167)
    
    if use_forecast:
        window_hours = 168
        now_naive = make_naive(datetime.now(tz))
        historical_end = min(end_timestamp_naive, now_naive)
        historical_start = historical_end - timedelta(hours=window_hours - 1)
        
        app.logger.info(f"Fetching historical: {historical_start} to {historical_end}")
        try:
            historical_df = fetch_hourly_dataframe(historical_start, historical_end, pad_before_days=1, pad_after_days=0, include_precip=include_precip_features)
            app.logger.info(f"Historical data shape: {historical_df.shape}")
        except Exception as e:
            app.logger.warning(f"Error fetching historical data from archive API: {e}. Trying forecast API instead.")
            # Fallback: use forecast API for recent data
            try:
                forecast_df = fetch_forecast_dataframe(historical_start, historical_end)
                if include_precip_features:
                    # Try to add precip features
                    try:
                        precip_vars = "precipitation,rain,snowfall,precipitation_probability"
                        precip_params = {
                            "latitude": LATITUDE,
                            "longitude": LONGITUDE,
                            "timezone": TIMEZONE,
                            "hourly": precip_vars,
                            "precipitation_unit": "mm",
                            "forecast_days": 3
                        }
                        precip_res = requests.get(FORECAST_URL, params=precip_params, timeout=30)
                        if precip_res.status_code == 200:
                            precip_payload = precip_res.json()
                            precip_data = precip_payload.get("hourly")
                            if precip_data:
                                precip_df = pd.DataFrame(precip_data)
                                precip_df.rename(columns={
                                    "time": "obs_timestamp",
                                    "precipitation": "precip",
                                    "rain": "rain",
                                    "snowfall": "snowfall",
                                    "precipitation_probability": "precip_prob"
                                }, inplace=True)
                                precip_df["obs_timestamp"] = pd.to_datetime(precip_df["obs_timestamp"])
                                precip_df["obs_timestamp"] = precip_df["obs_timestamp"].dt.tz_localize(None)
                                forecast_df = forecast_df.merge(precip_df[["obs_timestamp", "precip", "rain", "snowfall", "precip_prob"]], 
                                                               on="obs_timestamp", how="left")
                    except:
                        pass
                historical_df = forecast_df
                app.logger.info(f"Using forecast data as fallback, shape: {historical_df.shape}")
            except Exception as e2:
                app.logger.error(f"Error fetching forecast data as fallback: {e2}")
                raise
        
        df_list = [historical_df]
        current_hours = len(historical_df)
        
        if current_hours < window_hours:
            missing_hours = window_hours - current_hours
            forecast_start = historical_end + timedelta(hours=1)
            forecast_end = forecast_start + timedelta(hours=missing_hours - 1)
            app.logger.info(f"Fetching forecast to fill gap: {forecast_start} to {forecast_end}")
            try:
                forecast_df = fetch_forecast_dataframe(forecast_start, forecast_end)
                app.logger.info(f"Forecast data shape: {forecast_df.shape}")
                df_list.append(forecast_df)
            except Exception as e:
                app.logger.error(f"Error fetching forecast data: {e}")
                app.logger.warning("Not enough hours available for forecast filling.")
        
        df = pd.concat(df_list, ignore_index=True)
        df = df.sort_values('obs_timestamp').reset_index(drop=True)
        if len(df) > window_hours:
            df = df.tail(window_hours)
    else:
        # For past dates, use archive API
        df = fetch_hourly_dataframe(start_timestamp_naive, end_timestamp_naive, include_precip=include_precip_features)
    
    initial_cols = ["temp", "obs_timestamp", "pressure", "wspd", "heat_index", "dewPt", "rh", "vis", "wc", "wdir", "wdir_cardinal", "clds",
                    "precip", "rain", "snowfall", "precip_prob" ]
    df = df[initial_cols]
    
    # Ensure we have at least 168 hours
    if len(df) < 168:
        app.logger.warning(f"Only have {len(df)} hours, need 168. Padding with last known values.")
        # Pad with last known values
        last_row = df.iloc[-1:].copy()
        while len(df) < 168:
            last_row['obs_timestamp'] = last_row['obs_timestamp'] + pd.Timedelta(hours=1)
            df = pd.concat([df, last_row], ignore_index=True)
            last_row = df.iloc[-1:].copy()
    
    df, _ = prepare_dataframe(df, start_timestamp_naive.strftime(DATE_FORMAT), end_timestamp_naive.strftime(DATE_FORMAT), include_precip_features=include_precip_features)
    if len(df) < 168:
        app.logger.warning(f"Prepared dataframe has {len(df)} rows, padding to 168.")
        last_row = df.iloc[-1:].copy()
        while len(df) < 168:
            df = pd.concat([df, last_row], ignore_index=True)
            last_row = df.iloc[-1:].copy()
        df = df.tail(168)
    return df 


def map_to_timestamp(predictions, target_date):
  start = target_date + timedelta(hours=1)
  end = start + timedelta(hours=23)
  target_hours = [x.to_pydatetime().strftime(DATE_FORMAT) for x in pd.date_range(start, end, freq="H")]
  return { h: predictions[idx] for idx, h in enumerate(target_hours)}

def map_to_timestamp_rain(predictions, target_date, num_hours=72):
  """Map rain predictions to timestamps for 72 hours"""
  start = target_date + timedelta(hours=1)
  end = start + timedelta(hours=num_hours - 1)
  target_hours = [x.to_pydatetime().strftime(DATE_FORMAT) for x in pd.date_range(start, end, freq="H")]
  return { h: float(predictions[0][idx]) for idx, h in enumerate(target_hours)}

def predict(df):
    predict_df = df[-168:].copy()
    predict_df_features = predict_df[cols_to_scale]
    predict_df_features = scaler.transform(predict_df_features.values).astype(np.float32)
    predict_df[cols_to_scale] = predict_df_features
    predictions = model(predict_df.to_numpy(dtype=np.float32).reshape(1, 168, 16))
    return predictions

def predict_rain(df):
    """Predict rainfall for 72 hours ahead"""
    if rain_model is None:
        return None
    
    predict_df = df[-168:].copy()
    
    # Ensure all rain features are present
    if not all(col in predict_df.columns for col in rain_feature_columns):
        app.logger.error(f"Missing rain features. Expected: {rain_feature_columns}")
        return None
    
    # Apply manual scaling (same as training)
    predict_df_features = predict_df[rain_feature_columns].to_numpy(dtype=np.float32)
    predict_df_scaled = (predict_df_features - rain_scaler_means) / rain_scaler_stds
    
    # Reshape for model: (1, 168, num_features)
    predictions = rain_model(predict_df_scaled.reshape(1, 168, len(rain_feature_columns)))
    
    # Clip negative values (rain can't be negative)
    predictions = np.maximum(predictions.numpy(), 0.0)
    return predictions

def fetch_forecast_dataframe(start_timestamp, end_timestamp):
    start_timestamp_naive = make_naive(start_timestamp)
    end_timestamp_naive = make_naive(end_timestamp)
    """Fetch forecast data from Open-Meteo (for future dates)"""
    # Open-Meteo forecast API doesn't use start_date/end_date, it returns forecast from now
    # So we need to filter the results
    base_vars = ",".join([
        "temperature_2m",
        "relativehumidity_2m",
        "dewpoint_2m",
        "pressure_msl",
        "cloudcover",
        "windspeed_10m",
        "winddirection_10m",
        "apparent_temperature"
    ])
    
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "hourly": base_vars,
        "temperature_unit": "fahrenheit",
        "windspeed_unit": "mph",
        "pressure_unit": "inchHg",
        "forecast_days": 3  # Request 3 days of forecast
    }
    
    app.logger.info(f"Fetching forecast from Open-Meteo with params: {params}")
    res = requests.get(FORECAST_URL, params=params, timeout=30)
    res.raise_for_status()
    payload = res.json()
    
    if "error" in payload:
        raise ValueError(f"Open-Meteo API error: {payload['error']}")
    
    hourly_units = payload.get("hourly_units", {})
    data = payload.get("hourly")
    if not data:
        raise ValueError("No hourly forecast data returned from Open-Meteo")

    df = pd.DataFrame(data)
    df.rename(columns={
        "time": "obs_timestamp",
        "temperature_2m": "temp",
        "dewpoint_2m": "dewPt",
        "relativehumidity_2m": "rh",
        "pressure_msl": "pressure",
        "cloudcover": "clds",
        "windspeed_10m": "wspd",
        "winddirection_10m": "wdir"
    }, inplace=True)
    
    # Handle visibility separately (may not be in forecast API)
    if "visibility" in df.columns:
        df.rename(columns={"visibility": "vis"}, inplace=True)
        vis_unit = hourly_units.get("visibility")
        if vis_unit == "m":
            df["vis"] = df["vis"] * METERS_TO_MILES
        elif vis_unit == "km":
            df["vis"] = df["vis"] * 0.621371
        df["vis"].fillna(10, inplace=True)
    else:
        # Set default visibility if not available
        df["vis"] = 10.0  # Default 10 miles

    df["obs_timestamp"] = pd.to_datetime(df["obs_timestamp"])
    df["pressure"] = df["pressure"] * (1 if hourly_units.get("pressure_msl") == "inHg" else HPA_TO_INHG)
    
    # Try to fetch precipitation data separately
    try:
        precip_vars = "precipitation,rain,snowfall,precipitation_probability"
        precip_params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "timezone": TIMEZONE,
            "hourly": precip_vars,
            "precipitation_unit": "mm",
            "forecast_days": 3
        }
        precip_res = requests.get(FORECAST_URL, params=precip_params, timeout=30)
        if precip_res.status_code == 200:
            precip_payload = precip_res.json()
            precip_data = precip_payload.get("hourly")
            if precip_data:
                precip_df = pd.DataFrame(precip_data)
                precip_df.rename(columns={
                    "time": "obs_timestamp",
                    "precipitation": "precip",
                    "rain": "rain",
                    "snowfall": "snowfall",
                    "precipitation_probability": "precip_prob"
                }, inplace=True)
                precip_df["obs_timestamp"] = pd.to_datetime(precip_df["obs_timestamp"])
                precip_df["obs_timestamp"] = precip_df["obs_timestamp"].dt.tz_localize(None)
                # Merge precipitation data
                df = df.merge(precip_df[["obs_timestamp", "precip", "rain", "snowfall", "precip_prob"]], 
                             on="obs_timestamp", how="left")
    except Exception as e:
        app.logger.warning(f"Could not fetch forecast precipitation data: {e}. Using default values.")
    
    # Set default values for precipitation columns if not present
    for col in ["precip", "rain", "snowfall"]:
        if col not in df.columns:
            df[col] = 0.0
    if "precip_prob" not in df.columns:
        df["precip_prob"] = 0.0
    df["heat_index"] = df.apply(lambda row: calculate_heat_index(row["temp"], row["rh"]), axis=1)
    df["wc"] = df.apply(lambda row: calculate_wind_chill(row["temp"], row["wspd"]), axis=1)
    df["wdir_cardinal"] = df.apply(lambda row: derive_wdir_cardinal(row["wdir"], row["wspd"]), axis=1)
    df["clds"] = df["clds"].apply(cloudcover_to_code)
    
    # Filter to requested time range
    df["obs_timestamp"] = df["obs_timestamp"].dt.tz_localize(None)
    df = df[(df["obs_timestamp"] >= start_timestamp_naive) & (df["obs_timestamp"] <= end_timestamp_naive)]
    
    app.logger.info(f"Filtered forecast data: {len(df)} rows from {start_timestamp} to {end_timestamp}")
    
    if len(df) == 0:
        app.logger.warning(f"No forecast data in range {start_timestamp} to {end_timestamp}")
    
    return df

def predict_for_date(target_date):
    # Check if target_date is today or in the future
    tz = pytz.timezone(TIMEZONE)
    today = datetime.now(tz).date()
    
    # Ensure target_date is a date object for comparison
    if isinstance(target_date, datetime):
        target_date_only = target_date.date()
    else:
        target_date_only = target_date
    
    # Use forecast API for today and future dates (archive API has delay)
    use_forecast = target_date_only >= today
    
    try:
        app.logger.info(f"Predicting for {target_date}, use_forecast={use_forecast}")
        df = map_data_to_dataframe(target_date, use_forecast=use_forecast)
        app.logger.info(f"Dataframe shape: {df.shape}")
        predictions = predict(df)
        flattened = list(map(lambda x: math.floor(x), predictions.numpy().flatten().tolist()))
        result = map_to_timestamp(flattened, target_date)
        app.logger.info(f"Generated {len(result)} predictions")
        return result
    except Exception as e:
        app.logger.error(f"Error in predict_for_date: {str(e)}", exc_info=True)
        raise

def predict_rain_for_date(target_date):
    """Predict rainfall for 72 hours starting from target_date"""
    if rain_model is None:
        return None
    
    tz = pytz.timezone(TIMEZONE)
    today = datetime.now(tz).date()
    
    if isinstance(target_date, datetime):
        target_date_only = target_date.date()
    else:
        target_date_only = target_date
    
    # Use forecast API for today and future dates (archive API has delay)
    use_forecast = target_date_only >= today
    
    try:
        app.logger.info(f"Predicting rain for {target_date}, use_forecast={use_forecast}")
        df = map_data_to_dataframe(target_date, use_forecast=use_forecast, include_precip_features=True)
        
        predictions = predict_rain(df)
        if predictions is None:
            return None
        
        result = map_to_timestamp_rain(predictions, target_date, RAIN_OUTPUT_LENGTH)
        app.logger.info(f"Generated {len(result)} rain predictions")
        return result
    except Exception as e:
        app.logger.error(f"Error in predict_rain_for_date: {str(e)}", exc_info=True)
        return None

def predict_multiple_days(start_date, num_days=3):
    """Predict temperatures for multiple days ahead"""
    all_predictions = {}
    
    # Day 1: Use historical data (same as before)
    day1_predictions = predict_for_date(start_date)
    all_predictions.update(day1_predictions)
    
    if num_days <= 1:
        return all_predictions
    
    # For days 2-3: Use forecast data + model
    current_df = map_data_to_dataframe(start_date)
    
    for day_offset in range(1, num_days):
        target_date = start_date + timedelta(days=day_offset)
        
        # Get forecast data for this day (for all features)
        forecast_start = target_date
        forecast_end = target_date + timedelta(hours=23)
        
        try:
            forecast_df = fetch_forecast_dataframe(forecast_start, forecast_end)
            
            # Ensure forecast_df has same columns as current_df
            forecast_df = forecast_df[["temp", "obs_timestamp", "pressure", "wspd", "heat_index", "dewPt", "rh", "vis", "wc", "wdir", "wdir_cardinal", "clds"]]
            
            # Combine: last 144 hours from current_df + forecast for next 24h
            last_144h = current_df[-144:].copy()  # Last 6 days
            
            # Prepare combined dataframe - ensure same column order
            combined_df = pd.concat([last_144h, forecast_df], ignore_index=True)
            
            # Prepare dataframe (interpolation, encoding, etc.)
            combined_start = target_date - timedelta(hours=144)
            combined_df, _ = prepare_dataframe(
                combined_df,
                combined_start.strftime(DATE_FORMAT),
                forecast_end.strftime(DATE_FORMAT)
            )
            
            # Predict using model
            day_predictions = predict(combined_df)
            flattened = list(map(lambda x: math.floor(x), day_predictions.numpy().flatten().tolist()))
            day_predictions_dict = map_to_timestamp(flattened, target_date)
            all_predictions.update(day_predictions_dict)
            
            # Update current_df for next iteration (use predicted temp, forecast for other features)
            # For simplicity, we'll use forecast data for next iteration
            current_df = combined_df[-168:].copy()
            
        except Exception as e:
            app.logger.error(f"Error predicting day {day_offset + 1}: {e}")
            # If forecast fails, just skip this day
            break
    
    return all_predictions

def fetch_forecast_with_past_days(start_timestamp, end_timestamp, include_precip=False, past_days=2):
    """Fetch forecast data from Open-Meteo with past_days parameter to get recent historical data"""
    start_timestamp_naive = make_naive(start_timestamp)
    end_timestamp_naive = make_naive(end_timestamp)
    
    # Calculate how many forecast days we actually need
    tz = pytz.timezone(TIMEZONE)
    now = make_naive(datetime.now(tz))
    if end_timestamp_naive > now:
        # Need some future data
        hours_ahead = (end_timestamp_naive - now).total_seconds() / 3600
        forecast_days_needed = min(int(hours_ahead / 24) + 1, 3)  # Max 3 days
    else:
        # Only past data needed
        forecast_days_needed = 0
    
    base_vars = ",".join([
        "temperature_2m",
        "relativehumidity_2m",
        "dewpoint_2m",
        "pressure_msl",
        "cloudcover",
        "windspeed_10m",
        "winddirection_10m",
        "apparent_temperature"
    ])
    
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "hourly": base_vars,
        "temperature_unit": "fahrenheit",
        "windspeed_unit": "mph",
        "pressure_unit": "inchHg",
        "past_days": past_days  # Get past days of data
    }
    
    # Only add forecast_days if we need future data
    if forecast_days_needed > 0:
        params["forecast_days"] = forecast_days_needed
    
    app.logger.info(f"Fetching forecast with past_days from Open-Meteo with params: {params}")
    res = requests.get(FORECAST_URL, params=params, timeout=30)
    res.raise_for_status()
    payload = res.json()
    
    if "error" in payload:
        raise ValueError(f"Open-Meteo API error: {payload['error']}")
    
    hourly_units = payload.get("hourly_units", {})
    data = payload.get("hourly")
    if not data:
        raise ValueError("No hourly forecast data returned from Open-Meteo")

    df = pd.DataFrame(data)
    df.rename(columns={
        "time": "obs_timestamp",
        "temperature_2m": "temp",
        "dewpoint_2m": "dewPt",
        "relativehumidity_2m": "rh",
        "pressure_msl": "pressure",
        "cloudcover": "clds",
        "windspeed_10m": "wspd",
        "winddirection_10m": "wdir"
    }, inplace=True)
    
    # Handle visibility separately
    if "visibility" in df.columns:
        df.rename(columns={"visibility": "vis"}, inplace=True)
        vis_unit = hourly_units.get("visibility")
        if vis_unit == "m":
            df["vis"] = df["vis"] * METERS_TO_MILES
        elif vis_unit == "km":
            df["vis"] = df["vis"] * 0.621371
        df["vis"].fillna(10, inplace=True)
    else:
        df["vis"] = 10.0

    df["obs_timestamp"] = pd.to_datetime(df["obs_timestamp"])
    df["pressure"] = df["pressure"] * (1 if hourly_units.get("pressure_msl") == "inHg" else HPA_TO_INHG)
    
    # Try to fetch precipitation data separately if needed
    if include_precip:
        try:
            precip_vars = "precipitation,rain,snowfall,precipitation_probability"
            precip_params = {
                "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "timezone": TIMEZONE,
                "hourly": precip_vars,
                "precipitation_unit": "mm",
                "past_days": past_days
            }
            # Only add forecast_days if we need future data
            if forecast_days_needed > 0:
                precip_params["forecast_days"] = forecast_days_needed
            precip_res = requests.get(FORECAST_URL, params=precip_params, timeout=30)
            if precip_res.status_code == 200:
                precip_payload = precip_res.json()
                precip_data = precip_payload.get("hourly")
                if precip_data:
                    precip_df = pd.DataFrame(precip_data)
                    precip_df.rename(columns={
                        "time": "obs_timestamp",
                        "precipitation": "precip",
                        "rain": "rain",
                        "snowfall": "snowfall",
                        "precipitation_probability": "precip_prob"
                    }, inplace=True)
                    precip_df["obs_timestamp"] = pd.to_datetime(precip_df["obs_timestamp"])
                    precip_df["obs_timestamp"] = precip_df["obs_timestamp"].dt.tz_localize(None)
                    df = df.merge(precip_df[["obs_timestamp", "precip", "rain", "snowfall", "precip_prob"]], 
                                 on="obs_timestamp", how="left")
        except:
            pass
    
    # Set default values for precipitation columns if not present
    for col in ["precip", "rain", "snowfall"]:
        if col not in df.columns:
            df[col] = 0.0
    if "precip_prob" not in df.columns:
        df["precip_prob"] = 0.0
    
    df["heat_index"] = df.apply(lambda row: calculate_heat_index(row["temp"], row["rh"]), axis=1)
    df["wc"] = df.apply(lambda row: calculate_wind_chill(row["temp"], row["wspd"]), axis=1)
    df["wdir_cardinal"] = df.apply(lambda row: derive_wdir_cardinal(row["wdir"], row["wspd"]), axis=1)
    df["clds"] = df["clds"].apply(cloudcover_to_code)
    
    # Filter to requested time range
    df["obs_timestamp"] = df["obs_timestamp"].dt.tz_localize(None)
    df = df[(df["obs_timestamp"] >= start_timestamp_naive) & (df["obs_timestamp"] <= end_timestamp_naive)]
    
    app.logger.info(f"Filtered forecast with past_days data: {len(df)} rows from {start_timestamp} to {end_timestamp}")
    
    return df

def get_actual_temperatures(target_date):
  tz = pytz.timezone(TIMEZONE)
  now = make_naive(datetime.now(tz).replace(minute=0, second=0, microsecond=0))
  today = datetime.now(tz).date()

  start_timestamp = make_naive(target_date + timedelta(hours=1))
  end_timestamp = start_timestamp + timedelta(hours=23)
  effective_end = min(end_timestamp, now)

  hours_range = pd.date_range(start_timestamp, end_timestamp, freq="H")
  if effective_end < start_timestamp:
    return {ts.strftime(DATE_FORMAT): None for ts in hours_range}

  df = None
  # Calculate how many days back we need
  target_date_only = target_date.date() if isinstance(target_date, datetime) else target_date
  days_back = (today - target_date_only).days
  
  # Optimize: Skip archive API for yesterday/today (will fail anyway) and go straight to forecast API
  if days_back <= 2:
    # For recent dates (yesterday, today), use forecast API directly (faster)
    try:
      past_days_needed = min(days_back + 1, 2)  # Only fetch what we need (max 2 days)
      df = fetch_forecast_with_past_days(start_timestamp, effective_end, include_precip=False, past_days=past_days_needed)
      # Filter to only the hours we need
      df = df[(df["obs_timestamp"] >= start_timestamp) & (df["obs_timestamp"] <= effective_end)]
    except Exception as e2:
      app.logger.error(f"Failed to fetch actual temperatures from forecast API with past_days: {e2}")
      df = pd.DataFrame(columns=["obs_timestamp", "temp"])
  else:
    # For older dates, try archive API first
    today_naive = make_naive(datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0))
    archive_end = min(effective_end, today_naive + timedelta(hours=23))
    
    try:
      if archive_end <= now:
        df = fetch_hourly_dataframe(start_timestamp, archive_end, pad_before_days=0, pad_after_days=0)
        df = df[(df["obs_timestamp"] >= start_timestamp) & (df["obs_timestamp"] <= effective_end)]
    except requests.HTTPError as exc:
      app.logger.warning(f"Archive API failed for actual temperatures: {exc}")
      df = pd.DataFrame(columns=["obs_timestamp", "temp"])
    except Exception as exc:
      app.logger.error(f"Failed to fetch actual temperatures: {exc}")
      df = pd.DataFrame(columns=["obs_timestamp", "temp"])

  if df is None or len(df) == 0:
    return {ts.strftime(DATE_FORMAT): None for ts in hours_range}

  df = df[["obs_timestamp", "temp"]]
  dates_df = pd.DataFrame()
  dates_df["obs_timestamp"] = hours_range
  df = dates_df.merge(df, how='left', on='obs_timestamp')
  df["obs_timestamp"] = df["obs_timestamp"].dt.strftime(DATE_FORMAT)
  dicts = df.to_dict("records")
  reduced = {k["obs_timestamp"]: (None if pd.isnull(k["temp"]) else k["temp"]) for k in dicts}
  return reduced

def get_actual_rainfall(target_date, num_hours=72):
  """Get actual rainfall data for up to 72 hours"""
  tz = pytz.timezone(TIMEZONE)
  now = make_naive(datetime.now(tz).replace(minute=0, second=0, microsecond=0))
  today = datetime.now(tz).date()

  start_timestamp = make_naive(target_date + timedelta(hours=1))
  end_timestamp = start_timestamp + timedelta(hours=num_hours - 1)
  effective_end = min(end_timestamp, now)

  hours_range = pd.date_range(start_timestamp, end_timestamp, freq="H")
  if effective_end < start_timestamp:
    return {ts.strftime(DATE_FORMAT): None for ts in hours_range}

  df = None
  # Calculate how many days back we need
  target_date_only = target_date.date() if isinstance(target_date, datetime) else target_date
  days_back = (today - target_date_only).days
  
  # Optimize: Skip archive API for yesterday/today (will fail anyway) and go straight to forecast API
  if days_back <= 2:
    # For recent dates (yesterday, today), use forecast API directly (faster)
    try:
      past_days_needed = min(days_back + 1, 2)  # Only fetch what we need (max 2 days)
      df = fetch_forecast_with_past_days(start_timestamp, effective_end, include_precip=True, past_days=past_days_needed)
      # Filter to only the hours we need
      df = df[(df["obs_timestamp"] >= start_timestamp) & (df["obs_timestamp"] <= effective_end)]
    except Exception as e2:
      app.logger.error(f"Failed to fetch actual rainfall from forecast API with past_days: {e2}")
      df = pd.DataFrame(columns=["obs_timestamp", "rain"])
  else:
    # For older dates, try archive API first
    today_naive = make_naive(datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0))
    archive_end = min(effective_end, today_naive + timedelta(hours=23))
    
    try:
      if archive_end <= now:
        df = fetch_hourly_dataframe(start_timestamp, archive_end, pad_before_days=0, pad_after_days=0, include_precip=True)
        df = df[(df["obs_timestamp"] >= start_timestamp) & (df["obs_timestamp"] <= effective_end)]
    except requests.HTTPError as exc:
      app.logger.warning(f"Archive API failed for actual rainfall: {exc}")
      df = pd.DataFrame(columns=["obs_timestamp", "rain"])
    except Exception as exc:
      app.logger.error(f"Failed to fetch actual rainfall: {exc}")
      df = pd.DataFrame(columns=["obs_timestamp", "rain"])

  if df is None or len(df) == 0:
    return {ts.strftime(DATE_FORMAT): None for ts in hours_range}

  if "rain" not in df.columns:
    return {ts.strftime(DATE_FORMAT): None for ts in hours_range}

  df = df[["obs_timestamp", "rain"]]
  dates_df = pd.DataFrame()
  dates_df["obs_timestamp"] = hours_range
  df = dates_df.merge(df, how='left', on='obs_timestamp')
  df["obs_timestamp"] = df["obs_timestamp"].dt.strftime(DATE_FORMAT)
  dicts = df.to_dict("records")
  reduced = {k["obs_timestamp"]: (None if pd.isnull(k["rain"]) else float(k["rain"])) for k in dicts}
  return reduced

@app.route("/predictions")
@cross_origin()
def get_predictions():
    try:
        tz = pytz.timezone(TIMEZONE)
        today = datetime.now(tz).date()
        target_date_str = request.args["target_date"]
        target_date = datetime.strptime(target_date_str, "%Y-%m-%d")
        # Make target_date timezone-aware (start of day in local timezone)
        target_date = tz.localize(target_date.replace(hour=0, minute=0, second=0, microsecond=0))
        num_days = int(request.args.get("days", 1))  # Default to 1 day
        
        app.logger.info(f"Today: {today}, Target: {target_date_str} ({target_date.date()}), Days: {num_days}")
        
        # Get temperature predictions (always 24 hours for the selected date)
        temp_predictions = predict_for_date(target_date)
        
        # Get rain predictions (72 hours)
        rain_predictions = predict_rain_for_date(target_date) if rain_model is not None else None
        
        # Get actual temperatures only for the first day (if in the past)
        actual_temp = get_actual_temperatures(target_date) if target_date.date() <= today else None
        
        # Get actual rainfall (if in the past)
        actual_rain = get_actual_rainfall(target_date, RAIN_OUTPUT_LENGTH) if target_date.date() <= today and rain_model is not None else None

        # Merge results
        merged = {}
        for k in temp_predictions:
            entry = {
                "predicted_temp": temp_predictions[k],
                "actual_temp": actual_temp[k] if actual_temp and k in actual_temp else None
            }
            # Add rain predictions if available (only for first 24 hours to match temp)
            if rain_predictions and k in rain_predictions:
                entry["predicted_rain_mm"] = rain_predictions[k]
            else:
                entry["predicted_rain_mm"] = None
            
            # Add actual rain if available
            if actual_rain and k in actual_rain:
                entry["actual_rain_mm"] = actual_rain[k]
            else:
                entry["actual_rain_mm"] = None
            
            merged[k] = entry
        
        # Add remaining rain predictions (hours 25-72) if available
        if rain_predictions:
            for k in rain_predictions:
                if k not in merged:
                    entry = {
                        "predicted_temp": None,
                        "actual_temp": None,
                        "predicted_rain_mm": rain_predictions[k],
                        "actual_rain_mm": actual_rain[k] if actual_rain and k in actual_rain else None
                    }
                    merged[k] = entry
        
        response = app.response_class(response=json.dumps(merged),
                                      status=200,
                                      mimetype='application/json')
        return response
    except Exception as e:
        app.logger.error(f"Error in get_predictions: {str(e)}", exc_info=True)
        error_response = {
            "error": str(e),
            "message": "Failed to generate predictions"
        }
        return app.response_class(
            response=json.dumps(error_response),
            status=500,
            mimetype='application/json'
        )

