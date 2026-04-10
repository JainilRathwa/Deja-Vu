export default function RegionPanel({ result }) {
  const { overall_risk_label, overall_color, risk_score, overall_probability, points } = result;

  const counts = { Low: 0, Moderate: 0, High: 0, Critical: 0 };
  points.forEach(p => counts[p.risk_label]++);
  const total = points.length;

  return (
    <div className="region-panel">
      <div className="rp-header" style={{ borderColor: overall_color }}>
        <div className="rp-region">{result.region}</div>
        <div className="rp-state">{result.state}</div>
        <div className="rp-score" style={{ color: overall_color }}>
          {risk_score}<span className="rp-pct">%</span>
        </div>
        <div className="rp-label" style={{ color: overall_color }}>
          {overall_risk_label} Risk
        </div>
      </div>

      <div className="rp-breakdown">
        <div className="rp-section-title">Zone Breakdown</div>
        {[
          { label: "Low",      color: "#22c55e" },
          { label: "Moderate", color: "#f59e0b" },
          { label: "High",     color: "#ef4444" },
          { label: "Critical", color: "#ff0000" },
        ].map(b => {
          const pct = total > 0 ? (counts[b.label] / total) * 100 : 0;
          return (
            <div key={b.label} className="rp-bar-row">
              <span className="rp-bar-label" style={{ color: b.color }}>{b.label}</span>
              <div className="rp-bar-track">
                <div className="rp-bar-fill" style={{ width: `${pct}%`, background: b.color }} />
              </div>
              <span className="rp-bar-count">{counts[b.label]}</span>
            </div>
          );
        })}
      </div>

      <div className="rp-note">
        Model trained on real Algerian Forest Fires dataset · {total} grid points analyzed
      </div>
    </div>
  );
}