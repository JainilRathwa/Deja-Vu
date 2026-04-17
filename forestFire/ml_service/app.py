"""
app.py  —  ForestFire India ML Service  (Full Feature Set v2)
===========================================================
Loads model.pkl trained with train_model.py (full 31 features)
and serves predictions via REST endpoints.

Endpoints
─────────
GET  /health
POST /predict       — single point risk score
POST /heatmap       — risk grid over a bbox
GET  /heatmap/india — cached 0.5° India grid (current month)
"""

import json
import logging
import math
import os
import pickle
from datetime import datetime

import numpy as np
import requests
from flask import Flask, jsonify, request
from flask_cors import CORS

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")
META_PATH  = os.environ.get("META_PATH",  "model_meta.json")
PORT       = int(os.environ.get("PORT", 5001))

app = Flask(__name__)
CORS(app)

# ─── Load model ───────────────────────────────────────────────────────────────
try:
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)
    with open(META_PATH) as f:
        META  = json.load(f)
    FEATURE_COLS = META["feature_cols"]
    INDIA_BBOX   = META.get("india_bbox", {"west":68,"east":97.5,"south":8,"north":37.5})
    WEATHER_GRID = META.get("weather_grid_deg", 0.25)
    log.info("Model loaded. %d features. ROC-AUC: %.4f",
             len(FEATURE_COLS), META.get("roc_auc", 0))
except FileNotFoundError:
    log.warning("model.pkl not found — run train_model.py first.")
    MODEL, META, FEATURE_COLS = None, {}, []
    INDIA_BBOX   = {"west":68,"east":97.5,"south":8,"north":37.5}
    WEATHER_GRID = 0.25

_india_cache: dict = {}


# ─── Fire Weather Index (FWI) computation ────────────────────────────────────

def compute_fwi(temp, rh, wind_ms, rain):
    """
    Simplified Canadian FWI system — same formula used by India's FSI.
    Inputs: temp (°C), rh (%), wind_ms (m/s), rain (mm)
    Returns: dict with ffmc, isi, bui, fwi
    """
    wind = wind_ms * 3.6   # m/s → km/h

    fmc_prev = 85.0
    bui_prev = 40.0

    # FFMC
    mo = 147.2 * (101 - fmc_prev) / (59.5 + fmc_prev)
    if rain > 0.5:
        rf = rain - 0.5
        mo = mo + 42.5 * rf * math.exp(-100 / (251 - mo)) * (1 - math.exp(-6.93 / rf))
        mo = min(mo, 250)

    ed = (0.942 * (rh ** 0.679)
          + 11 * math.exp((rh - 100) / 10)
          + 0.18 * (21.1 - temp) * (1 - 1 / math.exp(0.115 * rh)))
    ew = (0.618 * (rh ** 0.753)
          + 10 * math.exp((rh - 100) / 10)
          + 0.18 * (21.1 - temp) * (1 - 1 / math.exp(0.115 * rh)))

    if mo > ed:
        kd = (0.424 * (1 - (rh / 100) ** 1.7)
              + 0.0694 * math.sqrt(wind) * (1 - (rh / 100) ** 8))
        ko = kd * 0.581 * math.exp(0.0365 * temp)
        m  = ed + (mo - ed) * 10 ** (-ko)
    elif mo < ew:
        kw = (0.424 * (1 - ((100 - rh) / 100) ** 1.7)
              + 0.0694 * math.sqrt(wind) * (1 - ((100 - rh) / 100) ** 8))
        ko = kw * 0.581 * math.exp(0.0365 * temp)
        m  = ew - (ew - mo) * 10 ** (-ko)
    else:
        m = mo

    m    = max(0.0, min(m, 250.0))
    ffmc = 59.5 * (250 - m) / (147.2 + m)
    ffmc = max(0.0, min(ffmc, 101.0))

    # ISI
    fm  = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    fw  = math.exp(0.05039 * wind)
    ff  = 91.9 * math.exp(-0.1386 * fm) * (1 + (fm ** 5.31) / 4.93e7)
    isi = 0.208 * fw * ff

    # BUI
    if rain <= 1.5:
        pr = bui_prev
    else:
        b  = 0.092 * rain - 0.1386
        pr = max(0.0, bui_prev - 1.65 * b * math.exp(bui_prev / 64.0 - 3.0))

    dmc_approx = max(1.0, (1.894 * (temp + 1.1) * (100 - rh) * 0.0001 * 14.4) + pr)
    dc_approx  = max(1.0, dmc_approx * 1.8)

    if dmc_approx <= 0.4 * dc_approx:
        bui = 0.8 * dmc_approx * dc_approx / (dmc_approx + 0.4 * dc_approx)
    else:
        bui = dmc_approx - (1 - 0.8 * dc_approx / (dmc_approx + 0.4 * dc_approx)) * (
            0.92 + (0.0114 * dmc_approx) ** 1.7)
    bui = max(0.0, bui)

    # FWI
    fd = (1000 / (25 + 108.64 * math.exp(-0.023 * bui))
          if bui > 80
          else 0.626 * (bui ** 0.809) + 2)
    b  = 0.1 * isi * fd
    fwi = (math.exp(2.72 * (0.434 * math.log(b)) ** 0.647)
           if b > 1 else b)

    return {
        "ffmc": round(ffmc, 2),
        "isi":  round(isi,  2),
        "bui":  round(bui,  2),
        "fwi":  round(fwi,  2),
    }


# ─── Weather fetch (live Open-Meteo) ─────────────────────────────────────────

def snap(val, grid=None):
    g = grid or WEATHER_GRID
    return round(round(val / g) * g, 4)


def fetch_live_weather(lat, lon, date_str):
    """Fetch real weather from Open-Meteo for the given location and date."""
    lat_s, lon_s = snap(lat), snap(lon)
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat_s}&longitude={lon_s}"
        f"&start_date={date_str}&end_date={date_str}"
        "&daily=temperature_2m_max,relative_humidity_2m_mean,"
        "wind_speed_10m_max,wind_direction_10m_dominant,"
        "precipitation_sum,soil_moisture_0_to_7cm_mean,"
        "et0_fao_evapotranspiration,"
        "vapor_pressure_deficit_max,"
        "dew_point_2m_mean"
        "&timezone=Asia%2FKolkata"
    )
    try:
        r = requests.get(url, timeout=10).json()
        d = r.get("daily", {})
        if not d or "time" not in d:
            return None
        return {
            "temp_max":      float(d.get("temperature_2m_max",        [30])[0] or 30),
            "humidity_mean": float(d.get("relative_humidity_2m_mean", [55])[0] or 55),
            "wind_max":      float(d.get("wind_speed_10m_max",         [10])[0] or 10),
            "wind_direction":float(d.get("wind_direction_10m_dominant",[225])[0] or 225),
            "precip_day":    float(d.get("precipitation_sum",          [0])[0]  or 0),
            "soil_moisture": float(d.get("soil_moisture_0_to_7cm_mean",[0.2])[0] or 0.2),
            "evapotransp":   float(d.get("et0_fao_evapotranspiration", [4])[0]  or 4),
            "vpd_max":       float(d.get("vapor_pressure_deficit_max", [2.0])[0] or 2.0),
            "dewpoint_mean": float(d.get("dew_point_2m_mean",          [18.0])[0] or 18.0),
        }
    except Exception:
        return None


# ─── Feature building ─────────────────────────────────────────────────────────

def build_features(lat, lon, date, weather_override=None,
                   brightness=300.0, frp=5.0, confidence=60.0):
    """
    Build a single 31-feature vector matching FEATURE_COLS order.
    weather_override: dict with live weather values (optional; uses defaults if None).
    """
    month = date.month
    doy   = date.timetuple().tm_yday

    # Weather defaults (representative India average)
    wx = dict(
        temp_max=32.0, humidity_mean=55.0, wind_max=12.0,
        wind_direction=225.0, precip_day=0.0, precip_30d=15.0,
        soil_moisture=0.18, evapotransp=4.5,
        vpd_max=2.0, dewpoint_mean=18.0,
        lai_high_veg=1.4, lai_low_veg=0.9, lai_total=2.3,
    )
    if weather_override:
        wx.update(weather_override)
        if "precip_30d" not in weather_override:
            wx["precip_30d"] = wx["precip_day"] * 15

    # Compute FWI components from weather
    fwi_vals = compute_fwi(
        temp=wx["temp_max"],
        rh=wx["humidity_mean"],
        wind_ms=wx["wind_max"],
        rain=wx["precip_day"],
    )

    feat_map = {
        # Location
        "lat":        lat,
        "lon":        lon,
        "lat_norm":   (lat - INDIA_BBOX["south"]) / (INDIA_BBOX["north"] - INDIA_BBOX["south"]),
        "lon_norm":   (lon - INDIA_BBOX["west"])  / (INDIA_BBOX["east"]  - INDIA_BBOX["west"]),
        # Time (cyclical encoding)
        "month_sin":  math.sin(2 * math.pi * month / 12),
        "month_cos":  math.cos(2 * math.pi * month / 12),
        "doy_sin":    math.sin(2 * math.pi * doy   / 365),
        "doy_cos":    math.cos(2 * math.pi * doy   / 365),
        # Satellite
        "brightness": brightness,
        "frp":        frp,
        "confidence": confidence,
        # Weather
        "temp_max":      wx["temp_max"],
        "humidity_mean": wx["humidity_mean"],
        "wind_max":      wx["wind_max"],
        "wind_direction":wx["wind_direction"],
        "precip_day":    wx["precip_day"],
        "precip_30d":    wx["precip_30d"],
        "soil_moisture": wx["soil_moisture"],
        "evapotransp":   wx["evapotransp"],
        "vpd_max":       wx["vpd_max"],
        "dewpoint_mean": wx["dewpoint_mean"],
        # FWI components (computed)
        "ffmc": fwi_vals["ffmc"],
        "isi":  fwi_vals["isi"],
        "bui":  fwi_vals["bui"],
        "fwi":  fwi_vals["fwi"],
        # Vegetation
        "lai_high_veg": wx["lai_high_veg"],
        "lai_low_veg":  wx["lai_low_veg"],
        "lai_total":    wx["lai_total"],
        # Terrain defaults (flat, mid-elevation India average)
        "elevation":  500.0,
        "slope":      8.0,
        "aspect_sin": math.sin(math.radians(180)),
        "aspect_cos": math.cos(math.radians(180)),
    }
    return [feat_map[c] for c in FEATURE_COLS]


def risk_label(score):
    if score >= 0.75: return "critical"
    if score >= 0.55: return "high"
    if score >= 0.35: return "moderate"
    if score >= 0.15: return "low"
    return "minimal"


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "features":     len(FEATURE_COLS),
        "trained_at":   META.get("trained_at"),
        "roc_auc":      META.get("roc_auc"),
        "data_sources": META.get("data_sources", []),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single-point risk prediction.
    Body: { lat, lon, date?, brightness?, frp?, conf?, fetch_weather? }
    Set fetch_weather=true to pull live Open-Meteo weather for the date.
    """
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503

    data = request.get_json(force=True)
    try:
        lat  = float(data["lat"])
        lon  = float(data["lon"])
        date = datetime.fromisoformat(
            data.get("date", datetime.utcnow().date().isoformat())
        )
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400

    if not (INDIA_BBOX["south"] <= lat <= INDIA_BBOX["north"] and
            INDIA_BBOX["west"]  <= lon <= INDIA_BBOX["east"]):
        return jsonify({"error": "Coordinates outside India bounding box"}), 400

    # Optionally fetch real weather from Open-Meteo
    wx = None
    if data.get("fetch_weather", False):
        wx = fetch_live_weather(lat, lon, date.date().isoformat())

    feats = build_features(
        lat, lon, date,
        weather_override=wx,
        brightness=float(data.get("brightness", 300.0)),
        frp=float(data.get("frp", 5.0)),
        confidence=float(data.get("conf", 60.0)),
    )

    prob  = float(MODEL.predict_proba([feats])[0][1])
    label = risk_label(prob)

    return jsonify({
        "lat":          lat,
        "lon":          lon,
        "date":         date.isoformat(),
        "risk_score":   round(prob, 4),
        "risk_label":   label,
        "weather_used": wx is not None,
    })


@app.route("/heatmap", methods=["POST"])
def heatmap():
    """
    Risk grid over a bounding box.
    Body: { date, resolution?, bbox?, fetch_weather? }
    """
    if MODEL is None:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(force=True)
    try:
        date = datetime.fromisoformat(
            data.get("date", datetime.utcnow().date().isoformat())
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    res  = float(data.get("resolution", 0.5))
    bbox = data.get("bbox", INDIA_BBOX)

    lats = np.arange(bbox["south"], bbox["north"], res)
    lons = np.arange(bbox["west"],  bbox["east"],  res)

    # Build feature matrix (no per-cell weather fetch to keep response fast)
    rows = [build_features(float(lat), float(lon), date)
            for lat in lats for lon in lons]

    probs = MODEL.predict_proba(np.array(rows))[:, 1]

    cells, idx = [], 0
    for lat in lats:
        for lon in lons:
            s = float(probs[idx])
            cells.append({
                "lat":        round(float(lat), 4),
                "lon":        round(float(lon), 4),
                "risk_score": round(s, 4),
                "risk_label": risk_label(s),
            })
            idx += 1

    return jsonify({
        "date":       date.isoformat(),
        "resolution": res,
        "bbox":       bbox,
        "cells":      cells,
    })


@app.route("/heatmap/india")
def heatmap_india():
    """Cached 0.5° India grid for the current month (resets on 1st of each month)."""
    if MODEL is None:
        return jsonify({"error": "Model not loaded."}), 503

    date_key = datetime.utcnow().replace(day=1).date().isoformat()

    if date_key not in _india_cache:
        date  = datetime.fromisoformat(date_key)
        lats  = np.arange(INDIA_BBOX["south"], INDIA_BBOX["north"], 0.5)
        lons  = np.arange(INDIA_BBOX["west"],  INDIA_BBOX["east"],  0.5)
        rows  = [build_features(float(la), float(lo), date)
                 for la in lats for lo in lons]
        probs = MODEL.predict_proba(np.array(rows))[:, 1]

        cells, i = [], 0
        for la in lats:
            for lo in lons:
                s = float(probs[i])
                cells.append({
                    "lat":        round(float(la), 4),
                    "lon":        round(float(lo), 4),
                    "risk_score": round(s, 4),
                    "risk_label": risk_label(s),
                })
                i += 1

        _india_cache[date_key] = {
            "date": date_key, "resolution": 0.5,
            "bbox": INDIA_BBOX, "cells": cells,
        }
        log.info("India heatmap cached for %s (%d cells)", date_key, len(cells))

    return jsonify(_india_cache[date_key])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT,
            debug=os.environ.get("DEBUG", "false").lower() == "true")