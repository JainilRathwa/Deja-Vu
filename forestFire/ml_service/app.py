"""
Forest Fire Risk Predictor - Flask API
Endpoints: /regions, /predict-grid, /predict, /health
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle, os, numpy as np

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded ✓")
else:
    print("WARNING: model.pkl not found. Run train_model.py first.")

# ── Indian Forest Regions with realistic seasonal climate params ─────────────
REGIONS = [
    {"id":"corbett","name":"Jim Corbett NP","state":"Uttarakhand","lat":29.53,"lng":78.77,
     "climate":{"Temperature":35,"RH":35,"Ws":18,"Rain":0.2,"FFMC":82,"DMC":7.5,"DC":22,"ISI":4.8,"BUI":9.2,"FWI":3.1}},
    {"id":"sundarbans","name":"Sundarbans","state":"West Bengal","lat":21.94,"lng":88.88,
     "climate":{"Temperature":30,"RH":78,"Ws":12,"Rain":2.1,"FFMC":62,"DMC":3.5,"DC":8,"ISI":1.2,"BUI":4.0,"FWI":0.8}},
    {"id":"kaziranga","name":"Kaziranga NP","state":"Assam","lat":26.58,"lng":93.17,
     "climate":{"Temperature":28,"RH":72,"Ws":10,"Rain":1.8,"FFMC":65,"DMC":4.2,"DC":10,"ISI":1.5,"BUI":4.8,"FWI":1.0}},
    {"id":"kanha","name":"Kanha Tiger Reserve","state":"Madhya Pradesh","lat":22.33,"lng":80.61,
     "climate":{"Temperature":38,"RH":32,"Ws":16,"Rain":0.0,"FFMC":84,"DMC":8.2,"DC":23,"ISI":5.2,"BUI":9.8,"FWI":3.5}},
    {"id":"bandipur","name":"Bandipur NP","state":"Karnataka","lat":11.67,"lng":76.63,
     "climate":{"Temperature":36,"RH":38,"Ws":20,"Rain":0.0,"FFMC":83,"DMC":8.0,"DC":22,"ISI":5.8,"BUI":9.5,"FWI":3.8}},
    {"id":"periyar","name":"Periyar NP","state":"Kerala","lat":9.46,"lng":77.17,
     "climate":{"Temperature":27,"RH":80,"Ws":8,"Rain":3.5,"FFMC":55,"DMC":2.8,"DC":6,"ISI":0.8,"BUI":3.2,"FWI":0.5}},
    {"id":"ranthambore","name":"Ranthambore NP","state":"Rajasthan","lat":26.02,"lng":76.50,
     "climate":{"Temperature":41,"RH":22,"Ws":22,"Rain":0.0,"FFMC":87,"DMC":9.8,"DC":26,"ISI":7.5,"BUI":12.0,"FWI":5.2}},
    {"id":"pench","name":"Pench Tiger Reserve","state":"Madhya Pradesh","lat":21.68,"lng":79.31,
     "climate":{"Temperature":39,"RH":28,"Ws":17,"Rain":0.0,"FFMC":85,"DMC":8.8,"DC":24,"ISI":6.0,"BUI":10.5,"FWI":4.2}},
    {"id":"nagarhole","name":"Nagarhole NP","state":"Karnataka","lat":12.00,"lng":76.13,
     "climate":{"Temperature":34,"RH":45,"Ws":15,"Rain":0.0,"FFMC":80,"DMC":7.0,"DC":20,"ISI":4.0,"BUI":8.3,"FWI":2.8}},
    {"id":"mudumalai","name":"Mudumalai NP","state":"Tamil Nadu","lat":11.56,"lng":76.62,
     "climate":{"Temperature":35,"RH":42,"Ws":18,"Rain":0.0,"FFMC":81,"DMC":7.5,"DC":21,"ISI":4.5,"BUI":8.9,"FWI":3.1}},
    {"id":"tadoba","name":"Tadoba NP","state":"Maharashtra","lat":20.23,"lng":79.33,
     "climate":{"Temperature":40,"RH":25,"Ws":19,"Rain":0.0,"FFMC":86,"DMC":9.2,"DC":25,"ISI":6.8,"BUI":11.2,"FWI":4.8}},
    {"id":"simlipal","name":"Simlipal NP","state":"Odisha","lat":21.82,"lng":86.33,
     "climate":{"Temperature":37,"RH":38,"Ws":16,"Rain":0.0,"FFMC":83,"DMC":8.0,"DC":22,"ISI":5.0,"BUI":9.5,"FWI":3.5}},
    {"id":"valley_of_flowers","name":"Valley of Flowers","state":"Uttarakhand","lat":30.72,"lng":79.61,
     "climate":{"Temperature":18,"RH":70,"Ws":10,"Rain":1.0,"FFMC":60,"DMC":3.0,"DC":7,"ISI":1.0,"BUI":3.5,"FWI":0.6}},
    {"id":"dudhwa","name":"Dudhwa NP","state":"Uttar Pradesh","lat":28.48,"lng":80.79,
     "climate":{"Temperature":36,"RH":40,"Ws":14,"Rain":0.0,"FFMC":82,"DMC":7.8,"DC":21,"ISI":4.8,"BUI":9.2,"FWI":3.2}},
    {"id":"gir","name":"Gir Forest NP","state":"Gujarat","lat":21.12,"lng":70.82,
     "climate":{"Temperature":40,"RH":27,"Ws":20,"Rain":0.0,"FFMC":86,"DMC":9.0,"DC":25,"ISI":6.5,"BUI":10.9,"FWI":4.6}},
]

def risk_label(prob):
    if prob < 0.25: return "Low",     "#22c55e"
    if prob < 0.50: return "Moderate","#f59e0b"
    if prob < 0.75: return "High",    "#ef4444"
    return                  "Critical","#7f1d1d"

def perturb(base: dict, dlat: float, dlng: float, seed: int) -> dict:
    """Apply spatial variation to climate params."""
    rng = np.random.default_rng(seed)
    scale = {"Temperature":3,"RH":10,"Ws":5,"Rain":1.5,
             "FFMC":6,"DMC":2,"DC":4,"ISI":1.5,"BUI":2,"FWI":1}
    # farther from center → slightly different conditions
    dist = (dlat**2 + dlng**2)**0.5
    return {k: max(0, base[k] + rng.normal(0, scale[k]*0.4) + dist*rng.choice([-1,1])*0.5)
            for k in base}

@app.get('/health')
def health():
    return jsonify({"status":"ok","model_loaded": model is not None})

@app.get('/regions')
def get_regions():
    return jsonify({"regions": [{k:v for k,v in r.items() if k!='climate'} for r in REGIONS]})

@app.post('/predict-grid')
def predict_grid():
    """Return heatmap grid for a selected region."""
    if model is None:
        return jsonify({"error":"Model not loaded"}), 503
    body = request.get_json()
    region_id = body.get("region_id")
    region = next((r for r in REGIONS if r["id"] == region_id), None)
    if not region:
        return jsonify({"error": "Unknown region"}), 400

    base = region["climate"]
    center_lat, center_lng = region["lat"], region["lng"]
    GRID = 9   # 9×9 = 81 points
    SPAN = 1.2 # degrees

    lats = np.linspace(center_lat - SPAN, center_lat + SPAN, GRID)
    lngs = np.linspace(center_lng - SPAN, center_lng + SPAN, GRID)

    points = []
    rows = []
    coords = []
    seed = 0
    for lat in lats:
        for lng in lngs:
            p = perturb(base, lat - center_lat, lng - center_lng, seed)
            seed += 1
            rows.append([p["Temperature"],p["RH"],p["Ws"],p["Rain"],
                         p["FFMC"],p["DMC"],p["DC"],p["ISI"],p["BUI"],p["FWI"]])
            coords.append((lat, lng))

    import pandas as pd
    probs = model.predict_proba(pd.DataFrame(rows,
        columns=["Temperature","RH","Ws","Rain","FFMC","DMC","DC","ISI","BUI","FWI"]))[:,1]

    for (lat, lng), prob in zip(coords, probs):
        label, color = risk_label(prob)
        points.append({"lat": round(float(lat),4), "lng": round(float(lng),4),
                        "probability": round(float(prob),4),
                        "risk_label": label, "color": color})

    # Overall region risk = center prediction
    center_row = [[base["Temperature"],base["RH"],base["Ws"],base["Rain"],
                   base["FFMC"],base["DMC"],base["DC"],base["ISI"],base["BUI"],base["FWI"]]]
    center_prob = float(model.predict_proba(pd.DataFrame(center_row,
        columns=["Temperature","RH","Ws","Rain","FFMC","DMC","DC","ISI","BUI","FWI"]))[0][1])
    label, color = risk_label(center_prob)

    return jsonify({
        "region": region["name"], "state": region["state"],
        "center": {"lat": center_lat, "lng": center_lng},
        "overall_probability": round(center_prob, 4),
        "overall_risk_label": label, "overall_color": color,
        "risk_score": round(center_prob * 100, 1),
        "points": points
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)