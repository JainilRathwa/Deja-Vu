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
  unsubscribeById,
  getSubscribers,
  runAlertCheck,
  startAlertLoop,
  sendVerificationEmail,
  sendVerificationSMS,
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
// Zone data route — called by the dashboard every 30 min
// Returns risk scores for all 20 monitored forest zones from the ML service.
// Zones match the frontend ZONE_SEED exactly (same IDs Z01–Z20).
// ═══════════════════════════════════════════════════════════════════════════════

const FOREST_ZONES = [
  {id:"Z01",name:"Jim Corbett Core",   lat:29.53,lon:78.77,t:38,h:22,w:20},
  {id:"Z02",name:"Rajaji West",        lat:30.00,lon:78.10,t:36,h:28,w:15},
  {id:"Z03",name:"Sariska Buffer",     lat:27.35,lon:76.42,t:42,h:14,w:28},
  {id:"Z04",name:"Ranthambore N",      lat:26.03,lon:76.50,t:40,h:19,w:22},
  {id:"Z05",name:"Manas Core",         lat:26.70,lon:91.00,t:31,h:62,w:9},
  {id:"Z06",name:"Kaziranga South",    lat:26.58,lon:93.17,t:28,h:72,w:7},
  {id:"Z07",name:"Namdapha East",      lat:27.50,lon:96.60,t:27,h:75,w:6},
  {id:"Z08",name:"Kanha Buffer",       lat:22.27,lon:80.60,t:36,h:38,w:14},
  {id:"Z09",name:"Pench Reserve",      lat:21.68,lon:79.32,t:43,h:12,w:28},
  {id:"Z10",name:"Satpura Core",       lat:22.58,lon:78.10,t:41,h:18,w:23},
  {id:"Z11",name:"Bandhavgarh E",      lat:23.72,lon:81.08,t:42,h:15,w:25},
  {id:"Z12",name:"Bastar Forest",      lat:19.55,lon:81.75,t:32,h:55,w:10},
  {id:"Z13",name:"Simlipal Core",      lat:21.85,lon:86.50,t:35,h:40,w:13},
  {id:"Z14",name:"Sundarban Fringe",   lat:21.95,lon:89.18,t:30,h:68,w:11},
  {id:"Z15",name:"Dalma Reserve",      lat:22.62,lon:86.20,t:37,h:33,w:16},
  {id:"Z16",name:"Bandipur North",     lat:11.70,lon:76.65,t:35,h:30,w:18},
  {id:"Z17",name:"Anamalai Hills",     lat:10.38,lon:77.10,t:33,h:48,w:12},
  {id:"Z18",name:"Nagarhole Core",     lat:12.05,lon:76.10,t:34,h:36,w:15},
  {id:"Z19",name:"Mudumalai East",     lat:11.57,lon:76.63,t:38,h:21,w:21},
  {id:"Z20",name:"Gir Forest East",    lat:21.12,lon:70.92,t:40,h:17,w:24},
];

// Simple in-memory cache so rapid dashboard refreshes don't spam the ML service
let zoneCache = { data: null, ts: 0 };
const ZONE_CACHE_TTL = 5 * 60 * 1000; // 5 minutes

app.get("/api/zones", async (req, res) => {
  // Return cache if still fresh
  if (zoneCache.data && (Date.now() - zoneCache.ts) < ZONE_CACHE_TTL) {
    return res.json(zoneCache.data);
  }
  try {
    const results = await Promise.all(FOREST_ZONES.map(async (zone) => {
      try {
        const pred = await mlPost("/predict", {
          lat: zone.lat, lon: zone.lon,
          date: new Date().toISOString().split("T")[0],
          fetch_weather: true,
        });
        return {
          id:          zone.id,
          risk:        Math.round((pred.fire_probability ?? pred.risk_score ?? 0.5) * 100),
          temperature: pred.temperature  ?? zone.t,
          humidity:    pred.humidity     ?? zone.h,
          wind_speed:  pred.wind_speed   ?? zone.w,
        };
      } catch {
        // ML service down for this zone — return fallback values
        return { id: zone.id, risk: null, temperature: zone.t, humidity: zone.h, wind_speed: zone.w };
      }
    }));
    const payload = { zones: results, timestamp: new Date().toISOString() };
    zoneCache = { data: payload, ts: Date.now() };
    res.json(payload);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});


// ═══════════════════════════════════════════════════════════════════════════════
// Alert routes
// ═══════════════════════════════════════════════════════════════════════════════

/**
 * POST /api/alerts/subscribe   (canonical)
 * POST /api/subscribe           (frontend alias)
 * Body: { name?, email?, phone?, zones?, threshold? }
 *
 * Saves subscriber, then fires a verification email + SMS in the background.
 */
async function handleSubscribe(req, res) {
  const result = subscribe(req.body);
  if (!result.success) return res.status(400).json(result);

  const { email, phone, name, threshold } = result.subscriber;

  // Send verification messages in the background — don't block the HTTP response
  if (email) {
    sendVerificationEmail(email, name || "Subscriber", threshold)
      .then((ok) => console.log(`[Subscribe] Verification email to ${email}: ${ok ? "sent" : "failed"}`))
      .catch((e) => console.error("[Subscribe] Email error:", e.message));
  }
  if (phone) {
    sendVerificationSMS(phone, threshold)
      .then((ok) => console.log(`[Subscribe] Verification SMS to ${phone}: ${ok ? "sent" : "failed"}`))
      .catch((e) => console.error("[Subscribe] SMS error:", e.message));
  }

  res.status(201).json(result);
}

app.post("/api/alerts/subscribe", handleSubscribe);
app.post("/api/subscribe",        handleSubscribe);   // frontend alias

/**
 * POST /api/alerts/unsubscribe   (by email/phone)
 * DELETE /api/subscribe           (frontend alias — by id)
 * POST /api/unsubscribe           (frontend alias — by id)
 */
app.post("/api/alerts/unsubscribe", (req, res) => {
  const result = unsubscribe(req.body);
  res.status(result.success ? 200 : 404).json(result);
});

// Frontend sends { id } — support both DELETE and POST for maximum compatibility
function handleUnsubscribeById(req, res) {
  const id = req.body?.id || req.params?.id;
  if (!id) return res.status(400).json({ success: false, message: "id required" });
  const result = unsubscribeById(id);
  res.status(result.success ? 200 : 404).json(result);
}
app.delete("/api/subscribe",   handleUnsubscribeById);
app.post("/api/unsubscribe",   handleUnsubscribeById);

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
 * GET /api/alerts/subscribers   (canonical)
 * GET /api/subscribers           (frontend alias — returns masked list + count)
 */
function handleGetSubscribers(req, res) {
  const subs = getSubscribers().map((s) => ({
    id:           s.id,
    name:         s.name,
    email:        s.email ? s.email.replace(/(.{2}).*(@.*)/, "$1***$2") : null,
    phone:        s.phone ? s.phone.replace(/(\d{2})\d{6}(\d{2})/, "$1xxxxxx$2") : null,
    zones:        s.zones,
    threshold:    s.threshold,
    subscribedAt: s.subscribedAt,
    alertCount:   s.alertCount,
  }));
  res.json({ count: subs.length, subscribers: subs });
}
app.get("/api/alerts/subscribers", handleGetSubscribers);
app.get("/api/subscribers",        handleGetSubscribers);   // frontend alias


// ─── Start ────────────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n🔥 ForestFire Backend  →  http://localhost:${PORT}`);
  console.log(`   ML Service          →  ${ML_SERVICE}`);
  console.log(`   FIRMS key           →  ${FIRMS_KEY ? "✓ set" : "✗ NOT SET"}`);
  console.log(`   Resend email        →  ${process.env.RESEND_API_KEY ? "✓ set" : "✗ NOT SET"}`);
  console.log(`   Fast2SMS            →  ${process.env.FAST2SMS_API_KEY ? "✓ set" : "✗ NOT SET"}\n`);
  startAlertLoop();
});