const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
const PORT = process.env.PORT || 3001;
const ML = process.env.ML_API_URL || 'http://localhost:5001';

app.use(cors());
app.use(express.json());

const proxy = (path) => async (req, res) => {
  try {
    const fn = req.method === 'GET' ? axios.get : axios.post;
    const r = await fn(`${ML}${path}`, req.method === 'POST' ? req.body : undefined);
    res.json(r.data);
  } catch (e) {
    res.status(e.response?.status || 500).json({ error: e.response?.data?.error || e.message });
  }
};

app.get('/api/health',        proxy('/health'));
app.get('/api/regions',       proxy('/regions'));
app.post('/api/predict-grid', proxy('/predict-grid'));
app.post('/api/predict',      proxy('/predict'));

app.listen(PORT, () => console.log(`Backend on http://localhost:${PORT} → ML: ${ML}`));