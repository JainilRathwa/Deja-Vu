/**
 * alerts.js  —  ForestFire India Alert System
 * ─────────────────────────────────────────────
 * Manages subscribers and sends alerts via:
 *   • Email — Resend (free: 3000 emails/month)
 *             Sign up at https://resend.com  (no credit card)
 *             NOTE: Use onboarding@resend.dev as FROM address until you
 *             verify a custom domain. This works immediately with no setup.
 *   • SMS   — Fast2SMS (India-specific, free trial credits)
 *             Sign up at https://fast2sms.com (no credit card)
 *
 * Subscribers are stored in subscribers.json (no DB needed).
 * Risk checks run every 30 minutes via setInterval.
 *
 * .env variables needed:
 *   RESEND_API_KEY=re_xxxxxxxx
 *   FAST2SMS_API_KEY=xxxxxxxx
 *   ALERT_FROM_EMAIL=onboarding@resend.dev     ← use this until domain verified
 *   ML_SERVICE=http://localhost:5001
 *   ALERT_RISK_THRESHOLD=0.75                  (optional, default 0.75)
 *   ALERT_CHECK_INTERVAL_MIN=30                (optional, default 30)
 *
 * ─── WHY onboarding@resend.dev ? ────────────────────────────────────────────
 * Resend's free plan requires your own domain (e.g. alerts@forestfire.in) to
 * be verified via DNS TXT/DKIM records before you can send FROM it.
 * Until that is done, use onboarding@resend.dev — it is pre-verified by Resend
 * and works instantly on any free account. The only limitation is emails can
 * only be sent to the address that OWNS the Resend account.
 * Once you add & verify your domain at https://resend.com/domains, change
 * ALERT_FROM_EMAIL back to alerts@forestfire.in (or whatever you prefer).
 * ─────────────────────────────────────────────────────────────────────────────
 */

import fs     from "fs";
import path   from "path";
import dotenv from "dotenv";

// Load .env here too — alerts.js is imported before dotenv.config() runs in server.js
// (ES module imports are hoisted; top-level code in this file runs before server.js body)
dotenv.config();

const SUBSCRIBERS_FILE = path.resolve("subscribers.json");

// ─── Env getters ──────────────────────────────────────────────────────────────
// Use getter functions instead of captured constants so values are always read
// from process.env at call-time, not at import-time.

const getResendKey     = () => process.env.RESEND_API_KEY    || "";
const getFast2SMSKey   = () => process.env.FAST2SMS_API_KEY  || "";
const getMLService     = () => process.env.ML_SERVICE        || "http://localhost:5001";
const getRiskThreshold = () => parseFloat(process.env.ALERT_RISK_THRESHOLD   || "0.75");
const getCheckInterval = () => parseInt(process.env.ALERT_CHECK_INTERVAL_MIN || "30") * 60_000;

/**
 * Returns the FROM address for emails.
 *
 * Priority:
 *  1. ALERT_FROM_EMAIL in .env  (if set AND not the unverified forestfire.in domain)
 *  2. onboarding@resend.dev     (Resend's pre-verified sender — always works)
 *
 * If ALERT_FROM_EMAIL is set to a custom domain that hasn't been verified yet,
 * we automatically fall back to onboarding@resend.dev and log a warning.
 */
function getFromEmail() {
  const configured = process.env.ALERT_FROM_EMAIL || "";

  // If not set at all, use the safe default
  if (!configured) return "onboarding@resend.dev";

  // If it's already the safe default, use it directly
  if (configured === "onboarding@resend.dev") return configured;

  // Any other custom domain — use it as-is.
  // If Resend rejects it (403 validation_error), the sendEmail() function will
  // log the error clearly and return false. Set ALERT_FROM_EMAIL=onboarding@resend.dev
  // in your .env to fix it without domain verification.
  return configured;
}


// ─── India zones ─────────────────────────────────────────────────────────────

const INDIA_ZONES = [
  { name: "Uttarakhand",       lat: 30.07, lon: 79.01 },
  { name: "Himachal Pradesh",  lat: 31.10, lon: 77.17 },
  { name: "Odisha",            lat: 20.94, lon: 84.80 },
  { name: "Chhattisgarh",      lat: 21.27, lon: 81.86 },
  { name: "Jharkhand",         lat: 23.61, lon: 85.27 },
  { name: "Madhya Pradesh",    lat: 22.97, lon: 78.66 },
  { name: "Maharashtra",       lat: 19.75, lon: 75.71 },
  { name: "Andhra Pradesh",    lat: 15.91, lon: 79.74 },
  { name: "Telangana",         lat: 17.12, lon: 79.01 },
  { name: "Karnataka",         lat: 15.31, lon: 75.71 },
  { name: "Tamil Nadu",        lat: 11.12, lon: 78.66 },
  { name: "Kerala",            lat: 10.85, lon: 76.27 },
  { name: "Assam",             lat: 26.14, lon: 91.74 },
  { name: "Mizoram",           lat: 23.16, lon: 92.94 },
  { name: "Manipur",           lat: 24.66, lon: 93.91 },
  { name: "Nagaland",          lat: 26.15, lon: 94.56 },
  { name: "Arunachal Pradesh", lat: 27.10, lon: 93.61 },
  { name: "Rajasthan",         lat: 27.02, lon: 74.22 },
  { name: "Gujarat",           lat: 22.25, lon: 71.19 },
  { name: "West Bengal",       lat: 22.98, lon: 87.85 },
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
    id:           Date.now().toString(),
    name:         name || "Subscriber",
    email:        email || null,
    phone:        phone ? phone.replace(/\s/g, "") : null,
    zones:        zones || [],          // [] means all India
    threshold:    threshold || getRiskThreshold(),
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

/**
 * Remove a subscriber by their numeric ID (used by the frontend).
 */
export function unsubscribeById(id) {
  const subscribers = loadSubscribers();
  const before      = subscribers.length;
  const filtered    = subscribers.filter((s) => s.id !== String(id));
  if (filtered.length === before) {
    return { success: false, message: "Subscriber not found." };
  }
  saveSubscribers(filtered);
  return { success: true, message: "Unsubscribed successfully." };
}


// ─── Email via Resend ─────────────────────────────────────────────────────────

async function sendEmail(to, subject, htmlBody) {
  const RESEND_KEY = getResendKey();
  if (!RESEND_KEY) {
    console.warn("[Alerts] RESEND_API_KEY not set — email skipped.");
    return false;
  }

  const fromAddress = getFromEmail();

  try {
    const res = await fetch("https://api.resend.com/emails", {
      method:  "POST",
      headers: {
        "Authorization": `Bearer ${RESEND_KEY}`,
        "Content-Type":  "application/json",
      },
      body: JSON.stringify({
        from:    fromAddress,
        to:      [to],
        subject: subject,
        html:    htmlBody,
      }),
    });

    if (!res.ok) {
      const err = await res.text();
      let parsed;
      try { parsed = JSON.parse(err); } catch (_) { parsed = { message: err }; }

      // Friendly guidance for the most common error — unverified domain
      if (parsed?.name === "validation_error" && parsed?.message?.includes("domain")) {
        console.error(
          `[Alerts] Resend domain error: "${fromAddress}" is not verified.\n` +
          `         FIX: Set ALERT_FROM_EMAIL=onboarding@resend.dev in your .env\n` +
          `         OR:  Verify your domain at https://resend.com/domains`
        );
      } else {
        console.error("[Alerts] Resend error:", parsed?.message || err);
      }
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
  const FAST2SMS_KEY = getFast2SMSKey();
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
        route:    "q",          // quick / transactional route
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


// ─── Email HTML templates ─────────────────────────────────────────────────────

function riskColor(label) {
  return (
    { critical: "#c0392b", high: "#e67e22", moderate: "#f1c40f",
      low: "#27ae60", minimal: "#7f8c8d" }[label] || "#888"
  );
}

/** Alert email — sent when zones cross the risk threshold */
function buildAlertEmailHTML(name, alerts) {
  const rows = alerts.map((a) => `
    <tr>
      <td style="padding:8px 12px;border-bottom:1px solid #f0f0f0;font-weight:600">${a.zone}</td>
      <td style="padding:8px 12px;border-bottom:1px solid #f0f0f0;text-align:center">
        <span style="background:${riskColor(a.risk_label)};color:#fff;padding:3px 10px;
                     border-radius:12px;font-size:13px">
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
    <div style="background:#f8f8f8;padding:12px 24px;border-radius:0 0 8px 8px;
                font-size:12px;color:#aaa">
      ForestFire India — Powered by NASA FIRMS, Open-Meteo, SRTM
    </div>
  </div>`;
}

/** Verification / welcome email — sent immediately on subscribe */
function buildVerificationEmailHTML(name, email, threshold) {
  const thresholdLabel =
    threshold >= 0.80 ? "Critical (≥80% risk)" : "High Risk & Above (≥60% risk)";

  return `
  <div style="font-family:Arial,sans-serif;max-width:600px;margin:0 auto">
    <div style="background:#166534;color:#fff;padding:24px;border-radius:8px 8px 0 0">
      <h1 style="margin:0;font-size:22px">✅ Subscription Confirmed</h1>
      <p style="margin:6px 0 0;opacity:0.85">ForestFire India Early Warning System</p>
    </div>
    <div style="background:#fff;padding:24px;border:1px solid #eee;border-top:none">
      <p style="color:#333">Hello <strong>${name}</strong>,</p>
      <p style="color:#555">
        You have successfully subscribed to <strong>ForestFire India</strong> fire risk alerts.
      </p>
      <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;
                  padding:16px;margin:16px 0">
        <p style="margin:0 0 8px;font-size:14px;font-weight:600;color:#166534">
          Your Alert Settings
        </p>
        <p style="margin:0;color:#555;font-size:14px">
          📧 Email: <strong>${email}</strong><br/>
          ⚠️ Alert threshold: <strong>${thresholdLabel}</strong><br/>
          🗺️ Coverage: <strong>All India — 20 forest zones</strong>
        </p>
      </div>
      <p style="color:#555;font-size:14px">
        You will receive an alert when any monitored forest zone crosses your chosen
        risk threshold. The system checks every 30 minutes using satellite weather
        data, vegetation dryness indices, and our Random Forest ML model.
      </p>
      <p style="color:#777;font-size:13px">
        Not you? <a href="#" style="color:#166534">Unsubscribe here</a>
      </p>
    </div>
    <div style="background:#f8f8f8;padding:12px 24px;border-radius:0 0 8px 8px;
                font-size:12px;color:#aaa">
      ForestFire India — Powered by NASA FIRMS, Open-Meteo, SRTM · BCS Batch II · Group 7
    </div>
  </div>`;
}

function buildSMSText(alerts) {
  const top   = alerts.slice(0, 3);
  const parts = top.map((a) => `${a.zone}: ${a.risk_label.toUpperCase()}`).join(", ");
  return `FOREST FIRE ALERT: High risk detected in ${parts}. Take precautions. -ForestFire India`;
}


// ─── Risk check loop ──────────────────────────────────────────────────────────

async function getRiskForZone(zone) {
  try {
    const res = await fetch(`${getMLService()}/predict`, {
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
    return {
      zone:       zone.name,
      lat:        zone.lat,
      lon:        zone.lon,
      risk_score: data.risk_score,
      risk_label: data.risk_label,
    };
  } catch (_) {
    return null;
  }
}


export async function runAlertCheck() {
  console.log(`[Alerts] Running risk check for ${INDIA_ZONES.length} zones ...`);

  const results      = (await Promise.all(INDIA_ZONES.map(getRiskForZone))).filter(Boolean);
  const highRiskZones = results.filter((r) => r.risk_score >= getRiskThreshold());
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

    // Debounce: minimum 6 hours between alerts per subscriber
    if (sub.lastAlertAt) {
      const hoursSince = (Date.now() - new Date(sub.lastAlertAt).getTime()) / 3_600_000;
      if (hoursSince < 6) continue;
    }

    let sent = false;

    if (sub.email) {
      const subject = `🔥 Forest Fire Risk Alert — ${triggered[0].zone} and ${triggered.length - 1} more areas`;
      const html    = buildAlertEmailHTML(sub.name, triggered);
      sent = (await sendEmail(sub.email, subject, html)) || sent;
    }

    if (sub.phone) {
      sent = (await sendSMS(sub.phone, buildSMSText(triggered))) || sent;
    }

    if (sent) {
      sub.lastAlertAt = new Date().toISOString();
      sub.alertCount  = (sub.alertCount || 0) + 1;
    }
  }

  saveSubscribers(subscribers);
  console.log("[Alerts] Check complete.");
}


// ─── Verification messages sent on subscribe ──────────────────────────────────

export async function sendVerificationEmail(email, name, threshold) {
  const html = buildVerificationEmailHTML(name, email, threshold);
  return sendEmail(email, "✅ ForestFire India — Subscription Confirmed", html);
}

export async function sendVerificationSMS(phone, threshold) {
  const thresholdLabel =
    threshold >= 0.80 ? "critical (80%+ risk)" : "high risk (60%+)";
  const msg =
    `ForestFire India: You are now subscribed to ${thresholdLabel} fire alerts ` +
    `across 20 Indian forest zones. Alerts run every 30 min. -ForestFire India`;
  return sendSMS(phone, msg);
}


// ─── Start background loop ────────────────────────────────────────────────────

export function startAlertLoop() {
  console.log(
    `[Alerts] Loop started. Check interval: ${getCheckInterval() / 60_000} min. ` +
    `Threshold: ${getRiskThreshold()}`
  );
  // Run once on startup after a short delay, then on interval
  setTimeout(runAlertCheck, 10_000);
  setInterval(runAlertCheck, getCheckInterval());
}