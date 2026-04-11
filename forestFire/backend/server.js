/**
 * server.js  —  ForestFire India Backend
 * ───────────────────────────────────────
 * Uses Node.js built-in fetch (Node 18+) — NO node-fetch package needed.
 *
 * Routes
 * ──────
 * GET  /api/health
 * POST /api/predict
 * POST /api/heatmap
 * GET  /api/heatmap/india
 * GET  /api/live-fires?days=3&source=VIIRS_SNPP_NRT
 * GET  /api/live-fires/enriched?days=3
 * POST /api/alerts/subscribe
 * POST /api/alerts/unsubscribe
 * GET  /api/alerts/check         (manually trigger a risk check)
 * GET  /api/alerts/subscribers   (admin — list all subscribers)
 *
 * .env variables
 * ──────────────
 * PORT            = 3001
 * ML_SERVICE      = http://localhost:5001
 * FIRMS_API_KEY   = your NASA FIRMS MAP_KEY
 * RESEND_API_KEY  = re_xxxx   (free at resend.com)
 * FAST2SMS_API_KEY= xxxx      (free trial at fast2sms.com)
 * ALERT_FROM_EMAIL= alerts@yourdomain.com
 */

import express   from "express";
import cors      from "cors";
import { parse } from "csv-parse/sync";
import dotenv    from "dotenv";

import {
  subscribe,
  unsubscribe,
  getSubscribers,
  runAlertCheck,
  startAlertLoop,
} from "./alerts.js";

dotenv.config();

const app        = express();
const PORT       = process.env.PORT          || 3001;
const ML_SERVICE = process.env.ML_SERVICE    || "http://localhost:5001";
const FIRMS_KEY  = process.env.FIRMS_API_KEY || "";
const INDIA_AREA = "68,8,97.5,37.5";

app.use(cors());
app.use(express.json());


// ─── ML proxy helpers (native fetch — Node 18+) ───────────────────────────────

async function mlPost(path, body) {
  const res = await fetch(`${ML_SERVICE}${path}`, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`ML service ${res.status}: ${await res.text()}`);
  return res.json();
}

async function mlGet(path) {
  const res = await fetch(`${ML_SERVICE}${path}`);
  if (!res.ok) throw new Error(`ML service ${res.status}`);
  return res.json();
}


// ─── GET /api/health ──────────────────────────────────────────────────────────
app.get("/api/health", async (req, res) => {
  let ml = { status: "unreachable" };
  try { ml = await mlGet("/health"); } catch (_) {}
  res.json({ backend: "ok", ml_service: ml, timestamp: new Date().toISOString() });
});


// ─── POST /api/predict ────────────────────────────────────────────────────────
app.post("/api/predict", async (req, res) => {
  try { res.json(await mlPost("/predict", req.body)); }
  catch (err) { res.status(502).json({ error: err.message }); }
});


// ─── POST /api/heatmap ────────────────────────────────────────────────────────
app.post("/api/heatmap", async (req, res) => {
  try { res.json(await mlPost("/heatmap", req.body)); }
  catch (err) { res.status(502).json({ error: err.message }); }
});


// ─── GET /api/heatmap/india ───────────────────────────────────────────────────
app.get("/api/heatmap/india", async (req, res) => {
  try { res.json(await mlGet("/heatmap/india")); }
  catch (err) { res.status(502).json({ error: err.message }); }
});


// ─── GET /api/live-fires ──────────────────────────────────────────────────────
app.get("/api/live-fires", async (req, res) => {
  if (!FIRMS_KEY) {
    return res.status(503).json({
      error: "FIRMS_API_KEY not set in .env",
      hint:  "Get a free key at https://firms.modaps.eosdis.nasa.gov/api/",
    });
  }
  const days   = Math.min(parseInt(req.query.days || "3"), 10);
  const source = req.query.source || "VIIRS_SNPP_NRT";
  const url    = `https://firms.modaps.eosdis.nasa.gov/api/area/csv/${FIRMS_KEY}/${source}/${INDIA_AREA}/${days}`;

  try {
    const response = await fetch(url);
    if (!response.ok) return res.status(response.status).json({ error: `FIRMS ${response.status}` });
    const rows  = parse(await response.text(), { columns: true, skip_empty_lines: true });
    const fires = rows.map((r) => ({
      lat:        parseFloat(r.latitude  ?? r.lat),
      lon:        parseFloat(r.longitude ?? r.lon),
      brightness: parseFloat(r.bright_ti4 ?? r.brightness ?? 0),
      frp:        parseFloat(r.frp ?? 0),
      confidence: r.confidence ?? "n/a",
      acq_date:   r.acq_date,
      acq_time:   r.acq_time,
      satellite:  r.satellite ?? source,
    })).filter((f) => !isNaN(f.lat) && !isNaN(f.lon));
    res.json({ source, days, count: fires.length, fires });
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});


// ─── GET /api/live-fires/enriched ─────────────────────────────────────────────
app.get("/api/live-fires/enriched", async (req, res) => {
  if (!FIRMS_KEY) return res.status(503).json({ error: "FIRMS_API_KEY not set." });

  const days   = Math.min(parseInt(req.query.days || "3"), 10);
  const source = req.query.source || "VIIRS_SNPP_NRT";
  const url    = `https://firms.modaps.eosdis.nasa.gov/api/area/csv/${FIRMS_KEY}/${source}/${INDIA_AREA}/${days}`;

  try {
    const csvRes = await fetch(url);
    if (!csvRes.ok) throw new Error(`FIRMS ${csvRes.status}`);
    const rows   = parse(await csvRes.text(), { columns: true, skip_empty_lines: true });

    const enriched = await Promise.all(rows.map(async (r) => {
      const lat = parseFloat(r.latitude ?? r.lat);
      const lon = parseFloat(r.longitude ?? r.lon);
      let risk  = { risk_score: null, risk_label: "unknown" };
      try {
        risk = await mlPost("/predict", {
          lat, lon,
          date:       r.acq_date,
          brightness: parseFloat(r.bright_ti4 ?? r.brightness ?? 300),
          frp:        parseFloat(r.frp ?? 5),
          conf:       60,
        });
      } catch (_) {}
      return { lat, lon,
        brightness: parseFloat(r.bright_ti4 ?? r.brightness ?? 0),
        frp:        parseFloat(r.frp ?? 0),
        acq_date:   r.acq_date,
        acq_time:   r.acq_time,
        satellite:  r.satellite ?? source,
        risk_score: risk.risk_score,
        risk_label: risk.risk_label,
      };
    }));
    res.json({ source, days, count: enriched.length, fires: enriched });
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});


// ═══════════════════════════════════════════════════════════════════════════════
// Alert routes
// ═══════════════════════════════════════════════════════════════════════════════

/**
 * POST /api/alerts/subscribe
 * Body: { name, email?, phone?, zones?, threshold? }
 *
 * zones: array of state names e.g. ["Uttarakhand", "Odisha"]
 *        leave empty [] for all-India alerts
 * threshold: 0-1 risk score override (default: 0.75)
 */
app.post("/api/alerts/subscribe", (req, res) => {
  const result = subscribe(req.body);
  res.status(result.success ? 201 : 400).json(result);
});

/**
 * POST /api/alerts/unsubscribe
 * Body: { email? } or { phone? }
 */
app.post("/api/alerts/unsubscribe", (req, res) => {
  const result = unsubscribe(req.body);
  res.status(result.success ? 200 : 404).json(result);
});

/**
 * GET /api/alerts/check
 * Manually trigger a risk check and send alerts if thresholds are exceeded.
 */
app.get("/api/alerts/check", async (req, res) => {
  try {
    await runAlertCheck();
    res.json({ message: "Alert check completed." });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/**
 * GET /api/alerts/subscribers
 * Returns list of subscribers (phone/email masked for privacy).
 */
app.get("/api/alerts/subscribers", (req, res) => {
  const subs = getSubscribers().map((s) => ({
    id:           s.id,
    name:         s.name,
    email:        s.email ? s.email.replace(/(.{2}).*(@.*)/, "$1***$2") : null,
    phone:        s.phone ? s.phone.replace(/(\d{2})\d{6}(\d{2})/, "$1xxxxxx$2") : null,
    zones:        s.zones,
    subscribedAt: s.subscribedAt,
    alertCount:   s.alertCount,
  }));
  res.json({ count: subs.length, subscribers: subs });
});


// ─── Start ────────────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n🔥 ForestFire Backend  →  http://localhost:${PORT}`);
  console.log(`   ML Service          →  ${ML_SERVICE}`);
  console.log(`   FIRMS key           →  ${FIRMS_KEY ? "✓ set" : "✗ NOT SET"}`);
  console.log(`   Resend email        →  ${process.env.RESEND_API_KEY ? "✓ set" : "✗ NOT SET"}`);
  console.log(`   Fast2SMS            →  ${process.env.FAST2SMS_API_KEY ? "✓ set" : "✗ NOT SET"}\n`);
  startAlertLoop();
});