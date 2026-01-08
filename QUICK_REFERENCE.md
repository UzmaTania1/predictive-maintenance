# Quick Reference Card
## Predictive Maintenance - Week 3 & 4

---

## 🚀 Quick Start (5 Minutes)

```bash
# 1. Install dependencies
pip install xgboost lightgbm imbalanced-learn Flask Flask-CORS requests

# 2. Train models (15 min)
python week3_modeling.py

# 3. Start API
python week4_deployment.py

# 4. Test (new terminal)
python test_api.py
```

---

## 📁 File Structure

```
ML projects/
├── week1: preprocessing.py, preprocessed_sensor_data.csv
├── week2: feature_engineering.py, feature_engineered_data.csv
├── week3: week3_modeling.py → best_model.pkl, scaler.pkl
└── week4: week4_deployment.py, test_api.py
```

---

## 🔧 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Documentation |
| GET | `/health` | Health check |
| GET | `/model/info` | Model metrics |
| POST | `/predict` | Engineered features |
| POST | `/predict/raw` | Raw sensors (main) |
| POST | `/predict/batch` | Multiple predictions |

---

## 💻 API Usage

### Health Check
```bash
curl http://localhost:5000/health
```

### Single Prediction (Main Use Case)
```bash
curl -X POST http://localhost:5000/predict/raw \
  -H "Content-Type: application/json" \
  -d '{"temperature": 75, "vibration": 1.2, "pressure": 95}'
```

### Python Example
```python
import requests
r = requests.post('http://localhost:5000/predict/raw',
    json={'temperature': 75, 'vibration': 1.2, 'pressure': 95})
print(r.json()['risk_level'])
```

---

## 🎯 Risk Levels

| Probability | Level | Color | Action |
|-------------|-------|-------|--------|
| < 0.3 | LOW | 🟢 | Normal |
| 0.3-0.7 | MEDIUM | 🟡 | Inspect 48h |
| > 0.7 | HIGH | 🔴 | Immediate |

---

## 📊 Key Metrics to Mention

| Metric | Value | Why It Matters |
|--------|-------|----------------|
| Recall | ~91% | Catches 91% of failures |
| ROC-AUC | ~0.97 | Excellent discrimination |
| Features | 87 | Rich feature engineering |
| Models | 4 | XGBoost best performer |

---

## 🛠 Troubleshooting

| Error | Solution |
|-------|----------|
| Model not loaded | Run `week3_modeling.py` first |
| Connection refused | Start `week4_deployment.py` |
| Import error | `pip install [package]` |
| Port in use | Change port in script |

---

## 🎤 Demo Checklist

### Week 3 Demo (5 min)
- [ ] Run `python week3_modeling.py`
- [ ] Show training output
- [ ] Open `week3_modeling_results.png`
- [ ] Explain SMOTE & GridSearchCV
- [ ] Show `model_comparison.csv`

### Week 4 Demo (5 min)
- [ ] Start `python week4_deployment.py`
- [ ] Run `python test_api.py`
- [ ] Show API responses
- [ ] Demo risk levels
- [ ] Live curl command

---

## 📝 Talking Points

**Week 3:**
- "Used SMOTE for class imbalance"
- "GridSearchCV for hyperparameter tuning"
- "Optimized for recall (catch failures)"
- "XGBoost best performer"

**Week 4:**
- "REST API for real-time predictions"
- "Auto-calculates 87 features"
- "Risk classification: LOW/MEDIUM/HIGH"
- "Production-ready deployment"

---

## ⚡ Sensor Thresholds

| Sensor | Normal | Warning | Critical |
|--------|--------|---------|----------|
| Temperature | 60-70°C | 70-80°C | >80°C |
| Vibration | 0.3-0.7 mm/s | 0.7-1.5 mm/s | >1.5 mm/s |
| Pressure | 95-105 bar | 85-95 bar | <85 bar |

---

## 🔑 Key Files Generated

**Week 3:**
- `best_model.pkl` - Trained model
- `scaler.pkl` - Feature scaler
- `feature_columns.json` - Feature list
- `model_info.json` - Metadata
- `week3_modeling_results.png` - Charts

**Week 4:**
- `week4_deployment.py` - API server
- `test_api.py` - Test suite

---

## 📞 Commands Cheat Sheet

```bash
# Navigate to project
cd "C:\Users\uzmat\Desktop\ML projects\ML projects"

# Install all dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy xgboost lightgbm imbalanced-learn Flask Flask-CORS requests

# Run Week 3
python week3_modeling.py

# Run Week 4 API (Terminal 1)
python week4_deployment.py

# Test API (Terminal 2)
python test_api.py

# Manual API test
curl http://localhost:5000/health
curl http://localhost:5000/model/info
```

---

**Good luck with your review! 🚀**

