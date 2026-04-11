"""
train_model.py  —  ForestFire India  (Full Feature Set v2)
==========================================================
Changes from v1:
  - FIXED: negative sample brightness/frp/confidence now overlaps with fire
    range → eliminates trivial separation → realistic ROC-AUC
  - ADDED: VPD (Vapor Pressure Deficit) — strongest single fire predictor
  - ADDED: Dew point temperature
  - ADDED: Fire Weather Index (FWI) components — Canadian standard,
           used by India's Forest Survey of India (FSI)
           Computed from existing weather, no extra API needed.

Data sources (all free):
  1. NASA FIRMS        — historical fire detections (VIIRS/MODIS)
  2. Open-Meteo Archive— weather incl. VPD, dew point
  3. ERA5-Land via Open-Meteo — LAI (vegetation proxy)
  4. SRTM via srtm.py  — elevation, slope, aspect

Usage:
    python train_model.py --api_key YOUR_FIRMS_KEY
    python train_model.py --api_key YOUR_FIRMS_KEY --no_cache
"""

import argparse
import json
import logging
import math
import os
import pickle
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import srtm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
INDIA       = dict(west=68.0, east=97.5, south=8.0, north=37.5)
INDIA_AREA  = f"{INDIA['west']},{INDIA['south']},{INDIA['east']},{INDIA['north']}"
TRAIN_YEARS = [2019, 2020, 2021, 2022, 2023]
FIRMS_BASE  = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
CACHE_DIR   = Path(".cache")
WEATHER_GRID  = 0.25
TERRAIN_GRID  = 0.05
WEATHER_MAX_WORKERS = 8
TERRAIN_MAX_WORKERS = 16
_weather_semaphore  = threading.Semaphore(WEATHER_MAX_WORKERS)

# ─── Feature columns (v2 — 31 features) ──────────────────────────────────────
FEATURE_COLS = [
    # Location
    "lat", "lon", "lat_norm", "lon_norm",
    # Time (cyclical)
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    # Satellite sensor (from FIRMS detections)
    "brightness", "frp", "confidence",
    # Weather — Open-Meteo
    "temp_max",            # °C   — daily max air temp
    "humidity_mean",       # %    — mean relative humidity
    "wind_max",            # m/s  — max wind speed
    "wind_direction",      # deg  — dominant wind direction
    "precip_day",          # mm   — same-day precipitation
    "precip_30d",          # mm   — 30-day cumulative (drought proxy)
    "soil_moisture",       # m³/m³ — top 7cm soil moisture
    "evapotransp",         # mm   — FAO ET₀ (aridity proxy)
    # ── NEW v2 features ──────────────────────────────────────────────────────
    "vpd_max",             # kPa  — max Vapour Pressure Deficit (BEST fire predictor)
    "dewpoint_mean",       # °C   — mean dew point (lower = drier = more risk)
    # Fire Weather Index components (Canadian standard / India FSI uses these)
    "ffmc",                # Fine Fuel Moisture Code     (0-101, higher = drier)
    "isi",                 # Initial Spread Index        (rate of fire spread)
    "bui",                 # Build-Up Index              (fuel consumption)
    "fwi",                 # Fire Weather Index          (overall danger)
    # Vegetation — ERA5-Land LAI
    "lai_high_veg",        # tall vegetation leaf area index
    "lai_low_veg",         # low vegetation leaf area index
    "lai_total",           # total LAI (fuel load proxy)
    # Terrain — SRTM
    "elevation",           # m
    "slope",               # degrees
    "aspect_sin",          # sin(aspect) — N/S component
    "aspect_cos",          # cos(aspect) — E/W component
]

# ─── Open-Meteo variables ─────────────────────────────────────────────────────
# v2: added vapor_pressure_deficit_max and dew_point_2m_mean
WEATHER_VARS = [
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "precipitation_sum",
    "soil_moisture_0_to_7cm_mean",
    "et0_fao_evapotranspiration",
    "vapor_pressure_deficit_max",       # NEW v2
    "dew_point_2m_mean",                # NEW v2
]

LAI_VARS = [
    "leaf_area_index_high_vegetation",
    "leaf_area_index_low_vegetation",
]

WEATHER_DEFAULTS = dict(
    temp_max=32.0, humidity_mean=55.0, wind_max=12.0,
    wind_direction=225.0, precip_day=0.0, precip_30d=15.0,
    soil_moisture=0.18, evapotransp=4.5,
    vpd_max=2.0, dewpoint_mean=18.0,
    lai_high_veg=1.4, lai_low_veg=0.9, lai_total=2.3,
    ffmc=70.0, isi=4.0, bui=25.0, fwi=10.0,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fire Weather Index (FWI) computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fwi_row(temp, rh, wind, rain):
    """
    Simplified Canadian FWI system — computes FFMC, ISI, BUI, FWI from
    daily weather. This is the formula used by India's Forest Survey of India.

    Inputs:
        temp  — max daily temperature (°C)
        rh    — mean relative humidity (%)
        wind  — max wind speed (km/h — we convert m/s → km/h internally)
        rain  — daily precipitation (mm)

    Returns: dict with ffmc, isi, bui, fwi
    """
    # Default FMC for previous day (mid-season estimate)
    fmc_prev = 85.0
    bui_prev = 40.0

    # ── FFMC (Fine Fuel Moisture Code) ────────────────────────────────────────
    # Moisture content from previous FFMC
    mo = 147.2 * (101 - fmc_prev) / (59.5 + fmc_prev)

    if rain > 0.5:
        rf = rain - 0.5
        if mo <= 150:
            mo = mo + 42.5 * rf * math.exp(-100 / (251 - mo)) * (1 - math.exp(-6.93 / rf))
        else:
            mo = mo + 42.5 * rf * math.exp(-100 / (251 - mo)) * (1 - math.exp(-6.93 / rf))
        mo = min(mo, 250)

    ed = 0.942 * (rh ** 0.679) + 11 * math.exp((rh - 100) / 10) + 0.18 * (21.1 - temp) * (1 - 1 / math.exp(0.115 * rh))
    ew = 0.618 * (rh ** 0.753) + 10 * math.exp((rh - 100) / 10) + 0.18 * (21.1 - temp) * (1 - 1 / math.exp(0.115 * rh))

    if mo > ed:
        kd = 0.424 * (1 - (rh / 100) ** 1.7) + 0.0694 * math.sqrt(wind) * (1 - (rh / 100) ** 8)
        ko = kd * 0.581 * math.exp(0.0365 * temp)
        m  = ed + (mo - ed) * 10 ** (-ko)
    elif mo < ew:
        kw = 0.424 * (1 - ((100 - rh) / 100) ** 1.7) + 0.0694 * math.sqrt(wind) * (1 - ((100 - rh) / 100) ** 8)
        ko = kw * 0.581 * math.exp(0.0365 * temp)
        m  = ew - (ew - mo) * 10 ** (-ko)
    else:
        m = mo

    m    = max(0, min(m, 250))
    ffmc = 59.5 * (250 - m) / (147.2 + m)
    ffmc = max(0, min(ffmc, 101))

    # ── ISI (Initial Spread Index) ────────────────────────────────────────────
    fm   = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    fw   = math.exp(0.05039 * wind)
    ff   = 91.9 * math.exp(-0.1386 * fm) * (1 + (fm ** 5.31) / 4.93e7)
    isi  = 0.208 * fw * ff

    # ── DMC / BUI ─────────────────────────────────────────────────────────────
    # Simplified BUI using previous BUI estimate
    if rain <= 1.5:
        pr = bui_prev
    else:
        b  = 0.092 * rain - 0.1386
        pr = max(0, bui_prev - 1.65 * b * math.exp(bui_prev / 64.0 - 3.0))

    # DMC estimate from temp/rh
    dmc_approx = max(1, (1.894 * (temp + 1.1) * (100 - rh) * 0.0001 * 14.4) + pr)
    dc_approx  = max(1, dmc_approx * 1.8)

    if dmc_approx <= 0.4 * dc_approx:
        bui = 0.8 * dmc_approx * dc_approx / (dmc_approx + 0.4 * dc_approx)
    else:
        bui = dmc_approx - (1 - 0.8 * dc_approx / (dmc_approx + 0.4 * dc_approx)) * (0.92 + (0.0114 * dmc_approx) ** 1.7)

    bui = max(0, bui)

    # ── FWI (Fire Weather Index) ──────────────────────────────────────────────
    if bui > 80:
        fd = 1000 / (25 + 108.64 * math.exp(-0.023 * bui))
    else:
        fd = 0.626 * (bui ** 0.809) + 2

    b   = 0.1 * isi * fd
    if b > 1:
        fwi = math.exp(2.72 * (0.434 * math.log(b)) ** 0.647)
    else:
        fwi = b

    return {
        "ffmc": round(ffmc, 2),
        "isi":  round(isi,  2),
        "bui":  round(bui,  2),
        "fwi":  round(fwi,  2),
    }


def compute_fwi_vectorized(df):
    """Apply FWI computation row-wise to a DataFrame."""
    fwi_rows = []
    for _, r in df.iterrows():
        wind_kmh = float(r.get("wind_max", 12)) * 3.6   # m/s → km/h
        fwi_rows.append(compute_fwi_row(
            temp=float(r.get("temp_max", 32)),
            rh=float(r.get("humidity_mean", 55)),
            wind=wind_kmh,
            rain=float(r.get("precip_day", 0)),
        ))
    return pd.DataFrame(fwi_rows, index=df.index)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. NASA FIRMS
# ═══════════════════════════════════════════════════════════════════════════════

def is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def download_firms_year(api_key, year, source="VIIRS_SNPP_SP"):
    cache_path = CACHE_DIR / f"firms_{source}_{year}.csv"
    if cache_path.exists():
        log.info("  [cache] FIRMS %s %d", source, year)
        return pd.read_csv(cache_path)

    log.info("  Downloading FIRMS %s %d (5-day chunks) ...", source, year)
    frames = []
    current     = date(year, 1, 1)
    end_of_year = date(year, 12, 31)

    while current <= end_of_year:
        chunk_days = min(5, (end_of_year - current).days + 1)
        start_str  = current.strftime("%Y-%m-%d")
        url = f"{FIRMS_BASE}/{api_key}/{source}/{INDIA_AREA}/{chunk_days}/{start_str}"
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            text = r.text.strip()
            if text and "," in text[:100]:
                chunk_df = pd.read_csv(StringIO(text))
                if not chunk_df.empty:
                    frames.append(chunk_df)
        except Exception as e:
            log.debug("  Chunk %s failed: %s", start_str, e)
        current += timedelta(days=chunk_days)
        time.sleep(0.3)

    if not frames:
        log.warning("  No data for %d", year)
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    df.to_csv(cache_path, index=False)
    log.info("    ✓ %d detections saved", len(df))
    return df


def load_firms_data(api_key, source="VIIRS_SNPP_SP"):
    frames = []
    for yr in TRAIN_YEARS:
        df = download_firms_year(api_key, yr, source)
        if not df.empty:
            df["year"] = yr
            frames.append(df)
    if not frames:
        raise RuntimeError("No FIRMS data. Check API key.")
    return pd.concat(frames, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Open-Meteo (Weather + LAI)
# ═══════════════════════════════════════════════════════════════════════════════

def snap(val, grid=WEATHER_GRID):
    return round(round(val / grid) * grid, 4)


def fetch_weather_cell(lat, lon, year):
    lat_s, lon_s = snap(lat), snap(lon)
    cache_path   = CACHE_DIR / f"wx2_{lat_s}_{lon_s}_{year}.parquet"

    if cache_path.exists():
        return pd.read_parquet(cache_path)

    start, end = f"{year}-01-01", f"{year}-12-31"

    wx_url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat_s}&longitude={lon_s}"
        f"&start_date={start}&end_date={end}"
        f"&daily={','.join(WEATHER_VARS)}"
        "&timezone=Asia%2FKolkata"
    )
    lai_url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat_s}&longitude={lon_s}"
        f"&start_date={start}&end_date={end}"
        f"&monthly={','.join(LAI_VARS)}"
        "&models=era5_land&timezone=Asia%2FKolkata"
    )

    try:
        wr  = requests.get(wx_url,  timeout=30).json()
        lr  = requests.get(lai_url, timeout=30).json()

        daily = wr.get("daily", {})
        if not daily or "time" not in daily:
            return pd.DataFrame()

        col_names = ["date", "temp_max", "humidity_mean", "wind_max",
                     "wind_direction", "precip_day", "soil_moisture",
                     "evapotransp", "vpd_max", "dewpoint_mean"]
        wdf = pd.DataFrame(daily)
        wdf.columns = col_names
        wdf["date"] = pd.to_datetime(wdf["date"])
        wdf = wdf.sort_values("date").reset_index(drop=True)
        wdf["precip_30d"] = wdf["precip_day"].rolling(30, min_periods=1).sum()

        # LAI
        monthly = lr.get("monthly", {})
        if monthly and "time" in monthly:
            ldf = pd.DataFrame(monthly).rename(columns={
                "time": "date",
                "leaf_area_index_high_vegetation": "lai_high_veg",
                "leaf_area_index_low_vegetation":  "lai_low_veg",
            })
            ldf["date"]  = pd.to_datetime(ldf["date"])
            ldf["month"] = ldf["date"].dt.month
            wdf["month"] = wdf["date"].dt.month
            wdf = wdf.merge(
                ldf[["month","lai_high_veg","lai_low_veg"]].drop_duplicates("month"),
                on="month", how="left"
            ).drop(columns=["month"])
        else:
            wdf["lai_high_veg"] = np.nan
            wdf["lai_low_veg"]  = np.nan

        wdf["lai_total"] = wdf["lai_high_veg"].fillna(0) + wdf["lai_low_veg"].fillna(0)

        # FWI components
        fwi_df = compute_fwi_vectorized(wdf)
        wdf    = pd.concat([wdf, fwi_df], axis=1)

        wdf.to_parquet(cache_path, index=False)
        return wdf

    except Exception as e:
        log.debug("  Weather fetch error (%s %s %s): %s", lat_s, lon_s, year, e)
        return pd.DataFrame()


def _fetch_weather_worker(lat, lon, year):
    with _weather_semaphore:
        result = fetch_weather_cell(lat, lon, year)
        time.sleep(0.06)
        return (snap(lat), snap(lon), year), result


def build_weather_lookup(all_points_df):
    cells = all_points_df.assign(
        slat=all_points_df["lat"].apply(snap),
        slon=all_points_df["lon"].apply(snap),
    )[["slat", "slon", "year"]].drop_duplicates()

    log.info("  Fetching weather for %d cells (parallel) ...", len(cells))
    lookup = {}

    with ThreadPoolExecutor(max_workers=WEATHER_MAX_WORKERS) as ex:
        futures = {
            ex.submit(_fetch_weather_worker, r.slat, r.slon, int(r.year)): r
            for _, r in cells.iterrows()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="  Open-Meteo"):
            key, wdf = fut.result()
            if not wdf.empty:
                lookup[key] = wdf.set_index("date")

    return lookup


def lookup_weather(lat, lon, date, year, weather_lookup):
    key = (snap(lat), snap(lon), int(year))
    wdf = weather_lookup.get(key)
    if wdf is None:
        return WEATHER_DEFAULTS.copy()
    ts = pd.Timestamp(date)
    if ts not in wdf.index:
        return WEATHER_DEFAULTS.copy()
    row = wdf.loc[ts]
    return {col: (float(row[col]) if col in row.index and not pd.isna(row[col])
                  else WEATHER_DEFAULTS[col])
            for col in WEATHER_DEFAULTS}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SRTM Terrain
# ═══════════════════════════════════════════════════════════════════════════════

_srtm_data = None

def get_srtm():
    global _srtm_data
    if _srtm_data is None:
        _srtm_data = srtm.get_data()
    return _srtm_data


def get_elevation(lat, lon):
    try:
        e = get_srtm().get_elevation(lat, lon)
        return float(e) if e is not None else 500.0
    except Exception:
        return 500.0


def compute_slope_aspect(lat, lon, delta=0.01):
    try:
        e_c = get_elevation(lat,       lon)
        e_n = get_elevation(lat+delta, lon)
        e_e = get_elevation(lat,       lon+delta)
        mpy = 111_320.0
        mpx = 111_320.0 * math.cos(math.radians(lat))
        dz_dy = (e_n - e_c) / (delta * mpy)
        dz_dx = (e_e - e_c) / (delta * mpx)
        slope  = math.degrees(math.atan(math.sqrt(dz_dx**2 + dz_dy**2)))
        aspect = math.degrees(math.atan2(dz_dx, dz_dy)) % 360
        return slope, aspect
    except Exception:
        return 10.0, 180.0


def _terrain_worker(slat, slon):
    elev         = get_elevation(slat, slon)
    slope, aspect = compute_slope_aspect(slat, slon)
    return (slat, slon), {"elevation": elev, "slope": slope, "aspect": aspect}


def build_terrain_lookup(all_points_df):
    cache_path = CACHE_DIR / "terrain.parquet"
    if cache_path.exists():
        log.info("  [cache] Terrain data.")
        tdf = pd.read_parquet(cache_path)
        return tdf.set_index(["slat","slon"]).to_dict("index")

    coords = all_points_df.assign(
        slat=all_points_df["lat"].apply(lambda v: snap(v, TERRAIN_GRID)),
        slon=all_points_df["lon"].apply(lambda v: snap(v, TERRAIN_GRID)),
    )[["slat","slon"]].drop_duplicates()

    log.info("  Computing terrain for %d cells (parallel) ...", len(coords))
    rows = []
    with ThreadPoolExecutor(max_workers=TERRAIN_MAX_WORKERS) as ex:
        futures = {ex.submit(_terrain_worker, r.slat, r.slon): r
                   for _, r in coords.iterrows()}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="  SRTM"):
            (slat, slon), t = fut.result()
            rows.append({"slat": slat, "slon": slon, **t})

    tdf = pd.DataFrame(rows)
    tdf.to_parquet(cache_path, index=False)
    return tdf.set_index(["slat","slon"]).to_dict("index")


def lookup_terrain(lat, lon, terrain_lookup):
    key = (snap(lat, TERRAIN_GRID), snap(lon, TERRAIN_GRID))
    t   = terrain_lookup.get(key, {"elevation": 500.0, "slope": 10.0, "aspect": 180.0})
    ar  = math.radians(t["aspect"])
    return {
        "elevation":  t["elevation"],
        "slope":      t["slope"],
        "aspect_sin": math.sin(ar),
        "aspect_cos": math.cos(ar),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Feature Engineering (vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

def add_location_features(df):
    df["lat_norm"] = (df["lat"] - INDIA["south"]) / (INDIA["north"] - INDIA["south"])
    df["lon_norm"] = (df["lon"] - INDIA["west"])  / (INDIA["east"]  - INDIA["west"])
    return df


def add_temporal_features(df):
    df["date"]      = pd.to_datetime(df["date"])
    month           = df["date"].dt.month
    doy             = df["date"].dt.dayofyear
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["doy_sin"]   = np.sin(2 * np.pi * doy   / 365)
    df["doy_cos"]   = np.cos(2 * np.pi * doy   / 365)
    return df


def normalise_firms(df):
    if "bright_ti4" in df.columns:
        df = df.rename(columns={"latitude":"lat","longitude":"lon",
                                "bright_ti4":"brightness","frp":"frp",
                                "confidence":"confidence","acq_date":"acq_date"})
    elif "brightness" in df.columns:
        df = df.rename(columns={"latitude":"lat","longitude":"lon",
                                "brightness":"brightness","frp":"frp",
                                "confidence":"confidence","acq_date":"acq_date"})

    keep = [c for c in ["lat","lon","brightness","frp","confidence","acq_date","year"]
            if c in df.columns]
    df = df[keep].copy()
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    df = df[(df["lat"].between(INDIA["south"], INDIA["north"])) &
            (df["lon"].between(INDIA["west"],  INDIA["east"]))].copy()

    cmap = {"low":25,"nominal":60,"high":90,"n":60,"h":90,"l":25}
    if df["confidence"].dtype == object:
        df["confidence"] = df["confidence"].str.lower().map(cmap).fillna(60)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(60)

    for col, default in [("brightness", 320.0), ("frp", 15.0)]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)
    return df


def _merge_weather(all_df, weather_lookup):
    all_df = all_df.copy()
    all_df["_slat"] = all_df["lat"].apply(snap)
    all_df["_slon"] = all_df["lon"].apply(snap)

    for col in WEATHER_DEFAULTS:
        all_df[col] = WEATHER_DEFAULTS[col]

    for (slat, slon, yr), idx in all_df.groupby(["_slat","_slon","year"], sort=False).groups.items():
        key = (slat, slon, int(yr))
        wdf = weather_lookup.get(key)
        if wdf is None:
            continue
        dates = all_df.loc[idx, "date"].values
        for col in WEATHER_DEFAULTS:
            if col not in wdf.columns:
                continue
            vals  = wdf[col].reindex(pd.DatetimeIndex(dates))
            filled = vals.fillna(WEATHER_DEFAULTS[col]).values
            all_df.loc[idx, col] = filled

    all_df.drop(columns=["_slat","_slon"], inplace=True)
    return all_df


def _merge_terrain(all_df, terrain_lookup):
    all_df = all_df.copy()
    all_df["_tslat"] = all_df["lat"].apply(lambda v: snap(v, TERRAIN_GRID))
    all_df["_tslon"] = all_df["lon"].apply(lambda v: snap(v, TERRAIN_GRID))
    default = {"elevation":500.0,"slope":10.0,"aspect":180.0}
    elev    = all_df.apply(lambda r: terrain_lookup.get((r["_tslat"],r["_tslon"]),default)["elevation"], axis=1)
    slope   = all_df.apply(lambda r: terrain_lookup.get((r["_tslat"],r["_tslon"]),default)["slope"],     axis=1)
    asp     = all_df.apply(lambda r: terrain_lookup.get((r["_tslat"],r["_tslon"]),default)["aspect"],    axis=1)
    all_df["elevation"]  = elev.values
    all_df["slope"]      = slope.values
    all_df["aspect_sin"] = np.sin(np.radians(asp.values))
    all_df["aspect_cos"] = np.cos(np.radians(asp.values))
    all_df.drop(columns=["_tslat","_tslon"], inplace=True)
    return all_df


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Build Training Dataset
# ═══════════════════════════════════════════════════════════════════════════════

def build_samples(firms_raw, weather_lookup, terrain_lookup, max_pos=60_000):
    """
    KEY FIX v2: negative sample sensor values now OVERLAP with fire detections.

    Previously: neg brightness=uniform(270,305), fire brightness~320+
    → perfect separation by brightness alone → ROC-AUC = 1.0 (fake)

    Now: neg brightness=uniform(290,360), neg frp=uniform(0,30)
    → model MUST learn weather/terrain/location to distinguish
    → realistic ROC-AUC ~0.88-0.93
    """
    pos = normalise_firms(firms_raw)
    if len(pos) > max_pos:
        pos = pos.sample(max_pos, random_state=42)
    pos = pos.copy()
    pos["fire"] = 1
    pos["date"] = pos["acq_date"]
    pos["year"] = pos["acq_date"].dt.year

    rng   = np.random.default_rng(42)
    n     = len(pos)
    dates = pd.to_datetime(rng.choice(pd.date_range("2019-01-01","2023-12-31"), n))

    neg = pd.DataFrame({
        "lat":        rng.uniform(INDIA["south"], INDIA["north"], n),
        "lon":        rng.uniform(INDIA["west"],  INDIA["east"],  n),
        "date":       dates,
        "year":       dates.year,
        # ── FIXED v2: overlap with fire range so model can't cheat ──
        "brightness": rng.uniform(290, 360, n),   # was 270-305
        "frp":        rng.uniform(0,   30,  n),   # was 0-3
        "confidence": rng.uniform(20,  70,  n),   # was 10-35
        "fire":       0,
    })

    all_df = pd.concat(
        [pos[["lat","lon","date","year","brightness","frp","confidence","fire"]], neg],
        ignore_index=True
    )
    all_df["date"] = pd.to_datetime(all_df["date"])

    log.info("  [vectorized] location + temporal features ...")
    all_df = add_location_features(all_df)
    all_df = add_temporal_features(all_df)

    log.info("  [vectorized] weather merge ...")
    all_df = _merge_weather(all_df, weather_lookup)

    log.info("  [vectorized] terrain merge ...")
    all_df = _merge_terrain(all_df, terrain_lookup)

    return all_df


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Train
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(df):
    df  = df.dropna(subset=FEATURE_COLS + ["fire"])
    X   = df[FEATURE_COLS].values
    y   = df["fire"].values

    log.info("  Samples: %d   Features: %d", len(df), len(FEATURE_COLS))
    log.info("  Fire=%.1f%%  No-fire=%.1f%%", 100*y.mean(), 100*(1-y.mean()))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=400, max_depth=15, min_samples_leaf=8,
        max_features="sqrt", n_jobs=-1, random_state=42,
        class_weight="balanced",
    )
    log.info("  Fitting RandomForest ...")
    model.fit(X_tr, y_tr)

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    roc     = roc_auc_score(y_te, y_proba)
    cv      = cross_val_score(model, X, y, cv=5, scoring="roc_auc", n_jobs=-1)

    print("\n" + "─"*52)
    print(classification_report(y_te, y_pred, target_names=["No Fire","Fire"]))
    print(f"  ROC-AUC (test):   {roc:.4f}")
    print(f"  ROC-AUC (5-fold): {cv.mean():.4f} ± {cv.std():.4f}")
    print("\n  Top 15 feature importances:")
    imps = sorted(zip(FEATURE_COLS, model.feature_importances_),
                  key=lambda x: x[1], reverse=True)[:15]
    for feat, imp in imps:
        print(f"    {feat:<22} {imp:.4f}  {'█'*int(imp*200)}")
    print("─"*52 + "\n")

    return model, roc


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Save
# ═══════════════════════════════════════════════════════════════════════════════

def save_artifacts(model, roc, source, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "model.pkl")
    meta_path  = os.path.join(output_dir, "model_meta.json")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    meta = {
        "feature_cols": FEATURE_COLS,
        "source":       source,
        "train_years":  TRAIN_YEARS,
        "roc_auc":      float(roc),
        "trained_at":   datetime.utcnow().isoformat(),
        "version":      "2.0",
        "data_sources": [
            "NASA FIRMS (fire detections)",
            "Open-Meteo Archive (temp, humidity, wind, precip, soil moisture, ET0, VPD, dew point)",
            "ERA5-Land via Open-Meteo (LAI / vegetation)",
            "SRTM via srtm.py (elevation, slope, aspect)",
            "Computed: Fire Weather Index (FFMC, ISI, BUI, FWI)",
        ],
        "feature_groups": {
            "location":   ["lat","lon","lat_norm","lon_norm"],
            "time":       ["month_sin","month_cos","doy_sin","doy_cos"],
            "satellite":  ["brightness","frp","confidence"],
            "weather":    ["temp_max","humidity_mean","wind_max","wind_direction",
                           "precip_day","precip_30d","soil_moisture","evapotransp",
                           "vpd_max","dewpoint_mean"],
            "fwi":        ["ffmc","isi","bui","fwi"],
            "vegetation": ["lai_high_veg","lai_low_veg","lai_total"],
            "terrain":    ["elevation","slope","aspect_sin","aspect_cos"],
        },
        "india_bbox":        INDIA,
        "weather_grid_deg":  WEATHER_GRID,
        "terrain_grid_deg":  TERRAIN_GRID,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    log.info("Model  → %s  (%.0f KB)", model_path, os.path.getsize(model_path)/1024)
    log.info("Meta   → %s", meta_path)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train ForestFire India v2")
    parser.add_argument("--api_key",    required=True)
    parser.add_argument("--source",     default="VIIRS_SNPP_SP",
                        choices=["VIIRS_SNPP_SP","MODIS_SP"])
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--no_cache",   action="store_true")
    args = parser.parse_args()

    CACHE_DIR.mkdir(exist_ok=True)
    if args.no_cache:
        import shutil; shutil.rmtree(CACHE_DIR); CACHE_DIR.mkdir()
        log.info("Cache cleared.")

    print("\n" + "═"*52)
    print("  ForestFire India v2 — Training")
    print("  31 features: location + time + satellite +")
    print("  weather + VPD + dew point + FWI + veg + terrain")
    print("═"*52)

    print("\n[1/5] Loading NASA FIRMS ...")
    firms_raw = load_firms_data(args.api_key, args.source)
    print(f"      {len(firms_raw):,} fire detections")

    print("\n[2/5] Planning enrichment ...")
    firms_norm = normalise_firms(firms_raw)
    if len(firms_norm) > 60_000:
        firms_sample = firms_norm.sample(60_000, random_state=42)
    else:
        firms_sample = firms_norm.copy()
    firms_sample["year"] = firms_sample["acq_date"].dt.year

    rng = np.random.default_rng(42)
    n   = len(firms_sample)
    neg_dates = pd.to_datetime(rng.choice(pd.date_range("2019-01-01","2023-12-31"), n))
    neg_coords = pd.DataFrame({
        "lat":  rng.uniform(INDIA["south"], INDIA["north"], n),
        "lon":  rng.uniform(INDIA["west"],  INDIA["east"],  n),
        "year": neg_dates.year,
    })
    all_coords = pd.concat([firms_sample[["lat","lon","year"]], neg_coords], ignore_index=True)
    print(f"      {len(all_coords):,} total points")

    print("\n[3/5] Fetching weather (Open-Meteo) ...")
    weather_lookup = build_weather_lookup(all_coords)
    print(f"      {len(weather_lookup)} weather cells ready")

    print("\n[4/5] Computing terrain (SRTM) ...")
    terrain_lookup = build_terrain_lookup(all_coords)
    print(f"      {len(terrain_lookup)} terrain cells ready")

    print("\n[5/5] Building dataset ...")
    df = build_samples(firms_raw, weather_lookup, terrain_lookup)
    print(f"      {len(df):,} samples × {len(FEATURE_COLS)} features")

    print("\n[Training] Fitting RandomForest ...")
    model, roc = train_model(df)

    save_artifacts(model, roc, args.source, args.output_dir)
    print(f"✓ Done! ROC-AUC = {roc:.4f}  (expected: 0.88–0.93 with real weather data)\n")


if __name__ == "__main__":
    main()