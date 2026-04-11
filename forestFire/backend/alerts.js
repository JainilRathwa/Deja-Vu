/**
 * alerts.js  —  ForestFire India Alert System
 * ─────────────────────────────────────────────
 * Manages subscribers and sends alerts via:
 *   • Email — Resend (free: 3000 emails/month)
 *             Sign up at https://resend.com  (no credit card)
 *   • SMS   — Fast2SMS (India-specific, free trial credits)
 *             Sign up at https://fast2sms.com (no credit card)
 *
 * Subscribers are stored in subscribers.json (no DB needed).
 * Risk checks run every 30 minutes via setInterval.
 *
 * .env variables needed:
 *   RESEND_API_KEY=re_xxxxxxxx
 *   FAST2SMS_API_KEY=xxxxxxxx
 *   ALERT_FROM_EMAIL=alerts@yourdomain.com   (must be verified in Resend)
 *   ML_SERVICE=http://localhost:5001
 *   ALERT_RISK_THRESHOLD=0.75               (optional, default 0.75)
 *   ALERT_CHECK_INTERVAL_MIN=30             (optional, default 30)
 */

import fs   from "fs";
import path from "path";

const SUBSCRIBERS_FILE = path.resolve("subscribers.json");
const RESEND_KEY       = process.env.RESEND_API_KEY    || "";
const FAST2SMS_KEY     = process.env.FAST2SMS_API_KEY  || "";
const FROM_EMAIL       = process.env.ALERT_FROM_EMAIL  || "alerts@forestfire.in";
const ML_SERVICE       = process.env.ML_SERVICE        || "http://localhost:5001";
const RISK_THRESHOLD   = parseFloat(process.env.ALERT_RISK_THRESHOLD       || "0.75");
const CHECK_INTERVAL   = parseInt(process.env.ALERT_CHECK_INTERVAL_MIN     || "30") * 60_000;

// India states with representative lat/lon for risk sampling
const INDIA_ZONES = [
  { name: "Uttarakhand",      lat: 30.07, lon: 79.01 },
  { name: "Himachal Pradesh", lat: 31.10, lon: 77.17 },
  { name: "Odisha",           lat: 20.94, lon: 84.80 },
  { name: "Chhattisgarh",     lat: 21.27, lon: 81.86 },
  { name: "Jharkhand",        lat: 23.61, lon: 85.27 },
  { name: "Madhya Pradesh",   lat: 22.97, lon: 78.66 },
  { name: "Maharashtra",      lat: 19.75, lon: 75.71 },
  { name: "Andhra Pradesh",   lat: 15.91, lon: 79.74 },
  { name: "Telangana",        lat: 17.12, lon: 79.01 },
  { name: "Karnataka",        lat: 15.31, lon: 75.71 },
  { name: "Tamil Nadu",       lat: 11.12, lon: 78.66 },
  { name: "Kerala",           lat: 10.85, lon: 76.27 },
  { name: "Assam",            lat: 26.14, lon: 91.74 },
  { name: "Mizoram",          lat: 23.16, lon: 92.94 },
  { name: "Manipur",          lat: 24.66, lon: 93.91 },
  { name: "Nagaland",         lat: 26.15, lon: 94.56 },
  { name: "Arunachal Pradesh",lat: 27.10, lon: 93.61 },
  { name: "Rajasthan",        lat: 27.02, lon: 74.22 },
  { name: "Gujarat",          lat: 22.25, lon: 71.19 },
  { name: "West Bengal",      lat: 22.98, lon: 87.85 },
];


// ─── Subscriber storage ───────────────────────────────────────────────────────

function loadSubscribers() {
  if (!fs.existsSync(SUBSCRIBERS_FILE)) return [];
  try {
    return JSON.parse(fs.readFileSync(SUBSCRIBERS_FILE, "utf8"));
  } catch (_) {
    return [];
  }
}

function saveSubscribers(subscribers) {
  fs.writeFileSync(SUBSCRIBERS_FILE, JSON.stringify(subscribers, null, 2));
}

export function getSubscribers() {
  return loadSubscribers();
}

/**
 * Add a new subscriber.
 * Returns { success, message, subscriber? }
 */
export function subscribe({ name, email, phone, zones, threshold }) {
  if (!email && !phone) {
    return { success: false, message: "Provide at least an email or phone number." };
  }
  if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    return { success: false, message: "Invalid email address." };
  }
  if (phone && !/^[6-9]\d{9}$/.test(phone.replace(/\s/g, ""))) {
    return { success: false, message: "Invalid Indian mobile number (10 digits, starts with 6-9)." };
  }

  const subscribers = loadSubscribers();
  const existing    = subscribers.find(
    (s) => (email && s.email === email) || (phone && s.phone === phone)
  );
  if (existing) {
    return { success: false, message: "Already subscribed with this email or phone." };
  }

  const subscriber = {
    id:          Date.now().toString(),
    name:        name || "Subscriber",
    email:       email || null,
    phone:       phone ? phone.replace(/\s/g, "") : null,
    zones:       zones || [],          // [] means all India
    threshold:   threshold || RISK_THRESHOLD,
    subscribedAt: new Date().toISOString(),
    lastAlertAt:  null,
    alertCount:   0,
  };

  subscribers.push(subscriber);
  saveSubscribers(subscribers);
  return { success: true, message: "Subscribed successfully.", subscriber };
}

/**
 * Remove a subscriber by email or phone.
 */
export function unsubscribe({ email, phone }) {
  const subscribers = loadSubscribers();
  const before      = subscribers.length;
  const filtered    = subscribers.filter(
    (s) => !(email && s.email === email) && !(phone && s.phone === phone)
  );
  if (filtered.length === before) {
    return { success: false, message: "Subscriber not found." };
  }
  saveSubscribers(filtered);
  return { success: true, message: "Unsubscribed successfully." };
}


// ─── Email via Resend ─────────────────────────────────────────────────────────

async function sendEmail(to, subject, htmlBody) {
  if (!RESEND_KEY) {
    console.warn("[Alerts] RESEND_API_KEY not set — email skipped.");
    return false;
  }
  try {
    const res = await fetch("https://api.resend.com/emails", {
      method:  "POST",
      headers: {
        "Authorization": `Bearer ${RESEND_KEY}`,
        "Content-Type":  "application/json",
      },
      body: JSON.stringify({
        from:    FROM_EMAIL,
        to:      [to],
        subject: subject,
        html:    htmlBody,
      }),
    });
    if (!res.ok) {
      const err = await res.text();
      console.error("[Alerts] Resend error:", err);
      return false;
    }
    return true;
  } catch (err) {
    console.error("[Alerts] Email send failed:", err.message);
    return false;
  }
}


// ─── SMS via Fast2SMS (India) ─────────────────────────────────────────────────

async function sendSMS(phone, message) {
  if (!FAST2SMS_KEY) {
    console.warn("[Alerts] FAST2SMS_API_KEY not set — SMS skipped.");
    return false;
  }
  try {
    const res = await fetch("https://www.fast2sms.com/dev/bulkV2", {
      method:  "POST",
      headers: {
        "authorization": FAST2SMS_KEY,
        "Content-Type":  "application/json",
      },
      body: JSON.stringify({
        route:    "q",                 // quick route (transactional)
        message:  message,
        language: "english",
        flash:    0,
        numbers:  phone,
      }),
    });
    const data = await res.json();
    if (!data.return) {
      console.error("[Alerts] Fast2SMS error:", data.message);
      return false;
    }
    return true;
  } catch (err) {
    console.error("[Alerts] SMS send failed:", err.message);
    return false;
  }
}


// ─── Alert email template ─────────────────────────────────────────────────────

function buildEmailHTML(name, alerts) {
  const rows = alerts.map((a) => `
    <tr>
      <td style="padding:8px 12px;border-bottom:1px solid #f0f0f0;font-weight:600">${a.zone}</td>
      <td style="padding:8px 12px;border-bottom:1px solid #f0f0f0;text-align:center">
        <span style="background:${riskColor(a.risk_label)};color:#fff;padding:3px 10px;border-radius:12px;font-size:13px">
          ${a.risk_label.toUpperCase()}
        </span>
      </td>
      <td style="padding:8px 12px;border-bottom:1px solid #f0f0f0;text-align:right;color:#555">
        ${(a.risk_score * 100).toFixed(0)}%
      </td>
    </tr>`).join("");

  return `
  <div style="font-family:Arial,sans-serif;max-width:600px;margin:0 auto">
    <div style="background:#c0392b;color:#fff;padding:24px;border-radius:8px 8px 0 0">
      <h1 style="margin:0;font-size:22px">🔥 Forest Fire Risk Alert</h1>
      <p style="margin:6px 0 0;opacity:0.85">ForestFire India Early Warning System</p>
    </div>
    <div style="background:#fff;padding:24px;border:1px solid #eee;border-top:none">
      <p style="color:#333">Hello <strong>${name}</strong>,</p>
      <p style="color:#555">High fire risk conditions have been detected in the following areas:</p>
      <table style="width:100%;border-collapse:collapse;margin:16px 0">
        <thead>
          <tr style="background:#f8f8f8">
            <th style="padding:10px 12px;text-align:left;font-size:13px;color:#888;font-weight:500">REGION</th>
            <th style="padding:10px 12px;text-align:center;font-size:13px;color:#888;font-weight:500">RISK LEVEL</th>
            <th style="padding:10px 12px;text-align:right;font-size:13px;color:#888;font-weight:500">SCORE</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      <p style="color:#777;font-size:13px">
        These predictions are based on satellite data, weather conditions,
        vegetation dryness, and terrain analysis. Please report any active
        fires to your local forest department immediately.
      </p>
      <p style="color:#777;font-size:13px">
        <a href="#" style="color:#c0392b">Unsubscribe from alerts</a>
      </p>
    </div>
    <div style="background:#f8f8f8;padding:12px 24px;border-radius:0 0 8px 8px;font-size:12px;color:#aaa">
      ForestFire India — Powered by NASA FIRMS, Open-Meteo, SRTM
    </div>
  </div>`;
}

function riskColor(label) {
  return { critical:"#c0392b", high:"#e67e22", moderate:"#f1c40f",
           low:"#27ae60", minimal:"#7f8c8d" }[label] || "#888";
}

function buildSMSText(alerts) {
  const top = alerts.slice(0, 3);
  const parts = top.map((a) => `${a.zone}: ${a.risk_label.toUpperCase()}`).join(", ");
  return `FOREST FIRE ALERT: High risk detected in ${parts}. Take precautions. -ForestFire India`;
}


// ─── Risk check loop ──────────────────────────────────────────────────────────

async function getRiskForZone(zone) {
  try {
    const res = await fetch(`${ML_SERVICE}/predict`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lat:           zone.lat,
        lon:           zone.lon,
        date:          new Date().toISOString().split("T")[0],
        fetch_weather: true,
      }),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return { zone: zone.name, lat: zone.lat, lon: zone.lon,
             risk_score: data.risk_score, risk_label: data.risk_label };
  } catch (_) {
    return null;
  }
}


export async function runAlertCheck() {
  console.log(`[Alerts] Running risk check for ${INDIA_ZONES.length} zones ...`);

  // Score all zones
  const results = (await Promise.all(INDIA_ZONES.map(getRiskForZone)))
    .filter(Boolean);

  const highRiskZones = results.filter((r) => r.risk_score >= RISK_THRESHOLD);
  console.log(`[Alerts] ${highRiskZones.length} high-risk zones found.`);

  if (highRiskZones.length === 0) return;

  const subscribers = loadSubscribers();
  console.log(`[Alerts] Notifying ${subscribers.length} subscribers ...`);

  for (const sub of subscribers) {
    // Filter to zones the subscriber cares about (empty = all)
    const relevant = sub.zones.length > 0
      ? highRiskZones.filter((z) => sub.zones.includes(z.zone))
      : highRiskZones;

    if (relevant.length === 0) continue;

    // Only alert if risk exceeds subscriber's personal threshold
    const triggered = relevant.filter((z) => z.risk_score >= sub.threshold);
    if (triggered.length === 0) continue;

    // Debounce: don't spam — minimum 6 hours between alerts per subscriber
    if (sub.lastAlertAt) {
      const hoursSince = (Date.now() - new Date(sub.lastAlertAt).getTime()) / 3_600_000;
      if (hoursSince < 6) continue;
    }

    let sent = false;

    if (sub.email) {
      const subject = `🔥 Forest Fire Risk Alert — ${triggered[0].zone} and ${triggered.length - 1} more areas`;
      const html    = buildEmailHTML(sub.name, triggered);
      sent = await sendEmail(sub.email, subject, html) || sent;
    }

    if (sub.phone) {
      const sms = buildSMSText(triggered);
      sent = await sendSMS(sub.phone, sms) || sent;
    }

    if (sent) {
      sub.lastAlertAt = new Date().toISOString();
      sub.alertCount  = (sub.alertCount || 0) + 1;
    }
  }

  saveSubscribers(subscribers);
  console.log("[Alerts] Check complete.");
}


// ─── Start background loop ────────────────────────────────────────────────────

export function startAlertLoop() {
  console.log(`[Alerts] Loop started. Check interval: ${CHECK_INTERVAL / 60_000} min. Threshold: ${RISK_THRESHOLD}`);
  // Run once on startup after a short delay, then on interval
  setTimeout(runAlertCheck, 10_000);
  setInterval(runAlertCheck, CHECK_INTERVAL);
}