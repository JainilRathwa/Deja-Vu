import { useState, useEffect } from "react";
import FireMap from "./components/FireMap";
import RegionPanel from "./components/RegionPanel";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:3001/api";

export default function App() {
  const [regions, setRegions] = useState([]);
  const [selected, setSelected] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API}/regions`)
      .then(r => r.json())
      .then(d => setRegions(d.regions || []))
      .catch(() => setError("Could not connect to backend."));
  }, []);

  const handleSelect = async (region) => {
    setSelected(region);
    setResult(null);
    setError(null);
    setLoading(true);
    try {
      const res = await fetch(`${API}/predict-grid`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ region_id: region.id }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <span className="header-icon">🔥</span>
        <div className="header-text">
          <h1>Forest Fire Risk Predictor</h1>
          <p>AI-powered · Trained on Algerian Forest Fires Dataset (UCI ML Repository)</p>
        </div>
        {result && (
          <div className="header-badge" style={{ background: result.overall_color + "22", border: `1px solid ${result.overall_color}` }}>
            <span style={{ color: result.overall_color }}>
              {result.overall_risk_label} Risk · {result.risk_score}%
            </span>
          </div>
        )}
      </header>

      <div className="app-body">
        {/* Left sidebar */}
        <aside className="sidebar">
          <div className="sidebar-title">Select Forest Region</div>
          <div className="region-list">
            {regions.map(r => (
              <button
                key={r.id}
                className={`region-btn ${selected?.id === r.id ? "active" : ""}`}
                onClick={() => handleSelect(r)}
              >
                <span className="region-name">{r.name}</span>
                <span className="region-state">{r.state}</span>
              </button>
            ))}
          </div>
          {loading && (
            <div className="sidebar-status">
              <span className="spinner" /> Analyzing…
            </div>
          )}
          {error && <div className="sidebar-error">⚠️ {error}</div>}
          {result && !loading && <RegionPanel result={result} />}
        </aside>

        {/* Map area */}
        <main className="map-area">
          <FireMap
            result={result}
            regions={regions}
            selected={selected}
            onSelectRegion={handleSelect}
            loading={loading}
          />
          {!selected && (
            <div className="map-overlay-hint">
              <div className="hint-box">
                <div className="hint-icon">🌲</div>
                <p>Select a forest region from the left panel<br />to see the fire risk heatmap</p>
              </div>
            </div>
          )}
        </main>
      </div>

      <footer className="app-footer">
        BCS Batch II · Group 7 · Model trained on real fire data (Faroudja ABID et al., 2019)
      </footer>
    </div>
  );
}