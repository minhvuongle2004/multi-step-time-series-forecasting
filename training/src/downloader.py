import datetime
from datetime import date, timedelta
import json
import os

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
# Hà Nội coordinates
LATITUDE = 21.0285
LONGITUDE = 105.8542
TIMEZONE = "Asia/Ho_Chi_Minh"
BASE_URL = "https://archive-api.open-meteo.com/v1/era5"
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

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter as time
import requests
from requests_cache import CachedSession


def fetch_date_range(start_date, end_date):
    """Fetch data for a date range from Open-Meteo"""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "timezone": TIMEZONE,
        "hourly": HOURLY_VARS,
        "temperature_unit": "fahrenheit",
        "windspeed_unit": "mph",
        "precipitation_unit": "mm",
        "pressure_unit": "inchHg"
    }
    return params


def send_requests():
    session = CachedSession('./data/weather_api_cache')
    start = time()
    
    # Open-Meteo allows date ranges, so we can fetch in chunks (e.g., monthly)
    # To avoid too many requests, fetch in 30-day chunks
    target_date = date(2000, 1, 1)
    today = datetime.date.today()
    
    # Create output directory
    os.makedirs('./data/hanoi_weather', exist_ok=True)
    
    chunk_days = 30  # Fetch 30 days at a time
    urls_and_params = []
    
    current_start = target_date
    while current_start < today:
        current_end = min(current_start + timedelta(days=chunk_days - 1), today - timedelta(days=1))
        params = fetch_date_range(current_start, current_end)
        urls_and_params.append((BASE_URL, params, current_start, current_end))
        current_start = current_end + timedelta(days=1)

    def fetch_data(url_params_tuple):
        url, params, start_d, end_d = url_params_tuple
        try:
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Save to file
            filename = f'./data/hanoi_weather/{start_d.strftime("%Y%m%d")}_{end_d.strftime("%Y%m%d")}.json'
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            
            from_cache = 'hit' if response.from_cache else 'miss'
            hourly_count = len(data.get('hourly', {}).get('time', []))
            return f'{start_d} to {end_d}: {hourly_count} hours ({from_cache})'
        except Exception as e:
            return f'{start_d} to {end_d}: ERROR - {str(e)}'

    with ThreadPoolExecutor(max_workers=4) as executor:  # Reduced workers to avoid rate limiting
        future_to_params = {executor.submit(fetch_data, params): params for params in urls_and_params}

        for future in as_completed(future_to_params):
            result = future.result()
            print(result)

    print(f'Elapsed: {time() - start:.3f} seconds')
    print(f'Data saved to ./data/hanoi_weather/')


if __name__ == '__main__':
    send_requests()
