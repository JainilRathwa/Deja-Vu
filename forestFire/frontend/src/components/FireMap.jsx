import { useEffect, useRef } from "react";

export default function FireMap({ result, regions, selected, onSelectRegion, loading }) {
  const mapRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const layersRef = useRef([]);

  // Init map once
  useEffect(() => {
    let isMounted = true;
    const init = async () => {
      const L = (await import("leaflet")).default;
      await import("leaflet/dist/leaflet.css");
      if (!isMounted || !mapRef.current) return;

      const map = L.map(mapRef.current, { zoomControl: true, scrollWheelZoom: true })
        .setView([22.5, 82.0], 5);
      mapInstanceRef.current = map;

      L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
        attribution: '© OpenStreetMap © CARTO',
        subdomains: "abcd", maxZoom: 19
      }).addTo(map);

      // Add region marker pins
      regions.forEach(r => {
        const icon = L.divIcon({
          className: "",
          html: `<div style="
            width:10px;height:10px;border-radius:50%;
            background:#f97316;border:2px solid #fff;
            box-shadow:0 0 6px #f97316aa;cursor:pointer;
          "></div>`,
          iconSize: [10, 10], iconAnchor: [5, 5]
        });
        L.marker([r.lat, r.lng], { icon })
          .addTo(map)
          .on("click", () => onSelectRegion(r))
          .bindTooltip(r.name, { permanent: false, direction: "top" });
      });
    };
    init();
    return () => { isMounted = false; };
  }, [regions]);

  // Draw heatmap when result changes
  useEffect(() => {
    const draw = async () => {
      if (!mapInstanceRef.current || !result) return;
      const L = (await import("leaflet")).default;
      const map = mapInstanceRef.current;

      // Remove old layers
      layersRef.current.forEach(l => map.removeLayer(l));
      layersRef.current = [];

      const pts = result.points || [];

      // Compute min/max probability for normalization
      const probs = pts.map(p => p.probability);
      const minP = Math.min(...probs);
      const maxP = Math.max(...probs);

      pts.forEach(pt => {
        const norm = maxP > minP ? (pt.probability - minP) / (maxP - minP) : pt.probability;
        const color = probToColor(pt.probability);
        const radius = 18000 + norm * 28000; // meters

        // Outer glow
        const outer = L.circle([pt.lat, pt.lng], {
          radius: radius * 1.6,
          fillColor: color,
          fillOpacity: 0.08,
          color: "transparent",
          weight: 0,
        }).addTo(map);

        // Inner circle
        const inner = L.circle([pt.lat, pt.lng], {
          radius,
          fillColor: color,
          fillOpacity: 0.38,
          color: color,
          weight: 0.5,
          opacity: 0.4,
        })
          .addTo(map)
          .bindPopup(`
            <div style="font-family:monospace;min-width:140px">
              <b style="color:${color}">${pt.risk_label} Risk</b><br/>
              Probability: <b>${(pt.probability*100).toFixed(1)}%</b><br/>
              <small>${pt.lat.toFixed(3)}, ${pt.lng.toFixed(3)}</small>
            </div>
          `);

        layersRef.current.push(outer, inner);
      });

      // Fly to region
      map.flyTo([result.center.lat, result.center.lng], 7, { duration: 1.4 });

      // Center marker
      const centerIcon = L.divIcon({
        className: "",
        html: `<div style="
          background:${result.overall_color};
          color:#fff;font-size:10px;font-weight:700;
          padding:4px 8px;border-radius:12px;
          box-shadow:0 0 12px ${result.overall_color}99;
          white-space:nowrap;
        ">${result.region}</div>`,
        iconAnchor: [0, 0]
      });
      const cm = L.marker([result.center.lat, result.center.lng], { icon: centerIcon }).addTo(map);
      layersRef.current.push(cm);
    };
    draw();
  }, [result]);

  return <div ref={mapRef} className="fire-map" />;
}

function probToColor(p) {
  if (p < 0.25) return "#22c55e";
  if (p < 0.50) return "#f59e0b";
  if (p < 0.75) return "#ef4444";
  return "#ff0000";
}