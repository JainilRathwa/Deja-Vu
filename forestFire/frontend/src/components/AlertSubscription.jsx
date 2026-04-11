/**
 * AlertSubscription.jsx
 * ─────────────────────
 * Subscription form for forest fire alerts.
 * Place in: frontend/src/components/AlertSubscription.jsx
 */

import { useState } from "react";

const INDIA_STATES = [
  "Uttarakhand", "Himachal Pradesh", "Odisha", "Chhattisgarh",
  "Jharkhand", "Madhya Pradesh", "Maharashtra", "Andhra Pradesh",
  "Telangana", "Karnataka", "Tamil Nadu", "Kerala", "Assam",
  "Mizoram", "Manipur", "Nagaland", "Arunachal Pradesh",
  "Rajasthan", "Gujarat", "West Bengal",
];

const API = import.meta.env.VITE_API_URL || "http://localhost:3001";

export default function AlertSubscription() {
  const [step,    setStep]    = useState("form");   // form | success | error
  const [mode,    setMode]    = useState("email");  // email | phone | both
  const [form,    setForm]    = useState({
    name: "", email: "", phone: "", zones: [], threshold: 0.75,
  });
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const toggle = (field, value) => {
    setForm((prev) => ({
      ...prev,
      zones: prev.zones.includes(value)
        ? prev.zones.filter((z) => z !== value)
        : [...prev.zones, value],
    }));
  };

  const handleSubmit = async () => {
    if (!form.name.trim()) { setMessage("Please enter your name."); return; }
    if (mode !== "phone" && !form.email.trim()) { setMessage("Please enter your email."); return; }
    if (mode !== "email" && !form.phone.trim()) { setMessage("Please enter your phone number."); return; }

    setLoading(true);
    setMessage("");
    try {
      const body = {
        name:      form.name,
        email:     (mode !== "phone")  ? form.email : undefined,
        phone:     (mode !== "email")  ? form.phone : undefined,
        zones:     form.zones,
        threshold: form.threshold,
      };
      const res  = await fetch(`${API}/api/alerts/subscribe`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(body),
      });
      const data = await res.json();
      if (data.success) {
        setStep("success");
      } else {
        setMessage(data.message || "Subscription failed. Please try again.");
      }
    } catch (err) {
      setMessage("Network error. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  // ── Success screen ──────────────────────────────────────────────────────────
  if (step === "success") {
    return (
      <div className="alert-card">
        <div className="alert-success-icon">✓</div>
        <h2>You're subscribed!</h2>
        <p>
          We'll alert you when forest fire risk exceeds{" "}
          <strong>{Math.round(form.threshold * 100)}%</strong> in{" "}
          {form.zones.length === 0
            ? "any region across India"
            : form.zones.join(", ")}.
        </p>
        <p className="alert-meta">
          {form.email && <span>📧 {form.email}</span>}
          {form.phone && <span>📱 {form.phone}</span>}
        </p>
        <button className="btn-secondary" onClick={() => setStep("form")}>
          Subscribe another
        </button>
      </div>
    );
  }

  // ── Form ────────────────────────────────────────────────────────────────────
  return (
    <div className="alert-card">
      <div className="alert-header">
        <span className="alert-icon">🔔</span>
        <div>
          <h2>Get Fire Risk Alerts</h2>
          <p>Free alerts via email or SMS when fire risk is high</p>
        </div>
      </div>

      {/* Name */}
      <div className="field-group">
        <label>Your name</label>
        <input
          type="text"
          placeholder="Rahul Sharma"
          value={form.name}
          onChange={(e) => setForm({ ...form, name: e.target.value })}
        />
      </div>

      {/* Contact mode toggle */}
      <div className="field-group">
        <label>Alert method</label>
        <div className="mode-toggle">
          {["email", "phone", "both"].map((m) => (
            <button
              key={m}
              className={`mode-btn ${mode === m ? "active" : ""}`}
              onClick={() => setMode(m)}
            >
              {m === "email" ? "📧 Email" : m === "phone" ? "📱 SMS" : "Both"}
            </button>
          ))}
        </div>
      </div>

      {/* Email */}
      {(mode === "email" || mode === "both") && (
        <div className="field-group">
          <label>Email address</label>
          <input
            type="email"
            placeholder="you@example.com"
            value={form.email}
            onChange={(e) => setForm({ ...form, email: e.target.value })}
          />
        </div>
      )}

      {/* Phone */}
      {(mode === "phone" || mode === "both") && (
        <div className="field-group">
          <label>Mobile number (India)</label>
          <div className="phone-input">
            <span className="phone-prefix">+91</span>
            <input
              type="tel"
              placeholder="9876543210"
              maxLength={10}
              value={form.phone}
              onChange={(e) => setForm({ ...form, phone: e.target.value.replace(/\D/g, "") })}
            />
          </div>
        </div>
      )}

      {/* State selection */}
      <div className="field-group">
        <label>
          States to monitor{" "}
          <span className="label-hint">
            ({form.zones.length === 0 ? "all India" : `${form.zones.length} selected`})
          </span>
        </label>
        <div className="states-grid">
          {INDIA_STATES.map((state) => (
            <button
              key={state}
              className={`state-chip ${form.zones.includes(state) ? "selected" : ""}`}
              onClick={() => toggle("zones", state)}
            >
              {state}
            </button>
          ))}
        </div>
        {form.zones.length > 0 && (
          <button className="clear-link" onClick={() => setForm({ ...form, zones: [] })}>
            Clear — switch to all India
          </button>
        )}
      </div>

      {/* Threshold */}
      <div className="field-group">
        <label>
          Alert when risk exceeds{" "}
          <strong>{Math.round(form.threshold * 100)}%</strong>
        </label>
        <div className="threshold-row">
          <span className="threshold-label low">Low</span>
          <input
            type="range"
            min="0.35"
            max="0.95"
            step="0.05"
            value={form.threshold}
            onChange={(e) => setForm({ ...form, threshold: parseFloat(e.target.value) })}
            className="threshold-slider"
          />
          <span className="threshold-label high">Critical</span>
        </div>
        <div className="threshold-badges">
          {[
            { label: "Moderate (35%+)", val: 0.35 },
            { label: "High (55%+)",     val: 0.55 },
            { label: "Critical (75%+)", val: 0.75 },
          ].map(({ label, val }) => (
            <button
              key={val}
              className={`threshold-preset ${form.threshold === val ? "active" : ""}`}
              onClick={() => setForm({ ...form, threshold: val })}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {message && <p className="error-msg">{message}</p>}

      <button
        className="btn-primary"
        onClick={handleSubmit}
        disabled={loading}
      >
        {loading ? "Subscribing…" : "Subscribe to Alerts"}
      </button>

      <p className="alert-footer">
        No spam. Alerts only when conditions are dangerous.
        You can unsubscribe at any time.
      </p>
    </div>
  );
}