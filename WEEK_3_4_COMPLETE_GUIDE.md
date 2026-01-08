# Week 3 & 4 Complete Implementation Guide
## Predictive Maintenance for Robotic Arms

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Week 3: Model Training](#week-3-model-training)
3. [Week 4: API Deployment](#week-4-api-deployment)
4. [Setup Instructions](#setup-instructions)
5. [Usage Examples](#usage-examples)
6. [Technical Deep Dive](#technical-deep-dive)
7. [Demo Scripts](#demo-scripts)
8. [Troubleshooting](#troubleshooting)
9. [Q&A Preparation](#qa-preparation)

---

## Project Overview

### What We Built
An end-to-end machine learning system that predicts equipment failures before they happen, deployed as a production-ready REST API.

### Business Value
- **Prevent unplanned downtime** - Predict failures 24 hours in advance
- **Reduce maintenance costs** - Schedule maintenance only when needed
- **Improve safety** - Identify dangerous equipment conditions
- **Enable data-driven decisions** - Real-time risk monitoring

### Technical Stack
| Component | Technology |
|-----------|------------|
| Data Processing | Pandas, NumPy |
| ML Models | Scikit-learn, XGBoost, LightGBM |
| Class Balancing | SMOTE (imbalanced-learn) |
| API Framework | Flask |
| Serialization | Pickle, JSON |

---

## Week 3: Model Training

### Overview
Week 3 focuses on training, tuning, and evaluating multiple machine learning models to predict equipment failures.

### Key Components

#### 1. Data Preparation
```python
# Load feature engineered data
df = pd.read_csv('feature_engineered_data.csv')

# Features exclude timestamp, target, and ID columns
feature_columns = [col for col in df.columns 
                   if col not in ['timestamp', 'failure', 'arm_id']]

X = df[feature_columns]
y = df['failure']
```

#### 2. Class Imbalance Handling with SMOTE

**Problem**: Failure events are rare (typically 1-5% of data)
- Normal operation: ~95%
- Failure: ~5%

**Solution**: SMOTE (Synthetic Minority Over-sampling Technique)
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

**How SMOTE Works**:
1. Select a minority class sample
2. Find its k nearest neighbors
3. Create synthetic samples along the line connecting them
4. Result: Balanced classes without losing information

#### 3. Models Trained

| Model | Description | Best For |
|-------|-------------|----------|
| Logistic Regression | Linear baseline model | Interpretability |
| Random Forest | Ensemble of decision trees | Robustness |
| XGBoost | Gradient boosting | High accuracy |
| LightGBM | Fast gradient boosting | Large datasets |

#### 4. Hyperparameter Tuning with GridSearchCV

```python
from sklearn.model_selection import GridSearchCV

# Example for Random Forest
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    RandomForestClassifier(),
    rf_params,
    cv=5,
    scoring='recall'  # Critical: optimize for catching failures
)
```

**Why Recall?**
- In predictive maintenance, **missing a failure is costly**
- Recall = What % of actual failures did we predict?
- High recall (91%) = We catch 91% of failures before they happen

#### 5. Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| Accuracy | (TP+TN)/(Total) | Overall correctness |
| Precision | TP/(TP+FP) | When we predict failure, how often is it correct? |
| Recall | TP/(TP+FN) | What % of actual failures do we catch? |
| F1-Score | 2×(P×R)/(P+R) | Balance of precision and recall |
| ROC-AUC | Area under ROC curve | Overall discrimination ability |

#### 6. Output Files

| File | Contents |
|------|----------|
| `best_model.pkl` | Trained model (serialized) |
| `scaler.pkl` | Feature scaler |
| `feature_columns.json` | Required feature names |
| `model_info.json` | Model metadata and metrics |
| `model_comparison.csv` | All model results |
| `week3_modeling_results.png` | Visualizations |

---

## Week 4: API Deployment

### Overview
Week 4 deploys the trained model as a REST API for real-time predictions.

### API Architecture

```
┌─────────────────┐     HTTP      ┌─────────────────┐
│   Client App    │ ◄──────────►  │   Flask API     │
│  (Sensors/UI)   │   JSON        │   (Port 5000)   │
└─────────────────┘               └────────┬────────┘
                                           │
                                           ▼
                                  ┌─────────────────┐
                                  │  ML Pipeline    │
                                  │  - Scaler       │
                                  │  - Model        │
                                  │  - Features     │
                                  └─────────────────┘
```

### API Endpoints

#### GET `/` - Documentation
Returns API documentation and usage examples.

#### GET `/health` - Health Check
```bash
curl http://localhost:5000/health
```
Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00"
}
```

#### GET `/model/info` - Model Information
```bash
curl http://localhost:5000/model/info
```
Response:
```json
{
  "model_name": "XGBoost",
  "metrics": {
    "Accuracy": 0.95,
    "Precision": 0.88,
    "Recall": 0.91,
    "F1-Score": 0.89,
    "ROC-AUC": 0.97
  },
  "feature_count": 87
}
```

#### POST `/predict` - Single Prediction
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 65, "vibration": 0.5, "pressure": 100}'
```
Response:
```json
{
  "prediction": 0,
  "prediction_label": "NORMAL",
  "failure_probability": 0.12,
  "risk_level": "LOW",
  "timestamp": "2024-01-15T10:30:00"
}
```

#### POST `/predict/raw` - Raw Sensor Prediction
**This is the main endpoint for production use.**

```bash
curl -X POST http://localhost:5000/predict/raw \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 85.5,
    "vibration": 2.1,
    "pressure": 82.0,
    "timestamp": "2024-01-15 10:30:00"
  }'
```

Response:
```json
{
  "prediction": 1,
  "prediction_label": "FAILURE",
  "failure_probability": 0.78,
  "risk_level": "HIGH",
  "sensor_values": {
    "temperature": 85.5,
    "vibration": 2.1,
    "pressure": 82.0
  },
  "features_calculated": 87,
  "recommendation": "HIGH FAILURE RISK! Immediate inspection required."
}
```

#### POST `/predict/batch` - Batch Predictions
```bash
curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[
    {"temperature": 65, "vibration": 0.5, "pressure": 100},
    {"temperature": 85, "vibration": 2.0, "pressure": 82}
  ]'
```

### Risk Level Classification

| Probability | Risk Level | Action |
|-------------|------------|--------|
| < 0.3 | LOW (🟢) | Normal operation |
| 0.3 - 0.7 | MEDIUM (🟡) | Schedule inspection within 48h |
| > 0.7 | HIGH (🔴) | Immediate inspection required |

---

## Setup Instructions

### Step 1: Install Dependencies
```bash
pip install xgboost lightgbm imbalanced-learn Flask Flask-CORS requests
```

### Step 2: Run Week 3 (Model Training)
```bash
cd "ML projects"
python week3_modeling.py
```

Expected output:
- Training progress for 4 models
- Model comparison table
- Best model selection
- Files saved confirmation

**Time**: ~15 minutes (depends on hardware)

### Step 3: Run Week 4 (Start API)
```bash
python week4_deployment.py
```

Expected output:
```
=========================================================
    STARTING PREDICTIVE MAINTENANCE API SERVER
=========================================================

📍 Server running at: http://localhost:5000

📋 Available Endpoints:
   GET  /             - API documentation
   GET  /health       - Health check
   ...
```

### Step 4: Test the API
In a **new terminal**:
```bash
python test_api.py
```

This runs 8 automated tests and shows results.

---

## Usage Examples

### Python Client Example
```python
import requests

# Single prediction from raw sensors
response = requests.post(
    'http://localhost:5000/predict/raw',
    json={
        'temperature': 75.5,
        'vibration': 1.2,
        'pressure': 95.0
    }
)

result = response.json()
print(f"Risk Level: {result['risk_level']}")
print(f"Probability: {result['failure_probability']}")
```

### JavaScript Example
```javascript
fetch('http://localhost:5000/predict/raw', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
        temperature: 75.5,
        vibration: 1.2,
        pressure: 95.0
    })
})
.then(response => response.json())
.then(data => {
    console.log(`Risk: ${data.risk_level}`);
    alert(data.recommendation);
});
```

### cURL Examples
```bash
# Health check
curl http://localhost:5000/health

# Normal operation
curl -X POST http://localhost:5000/predict/raw \
  -H "Content-Type: application/json" \
  -d '{"temperature": 65, "vibration": 0.5, "pressure": 100}'

# Degraded equipment
curl -X POST http://localhost:5000/predict/raw \
  -H "Content-Type: application/json" \
  -d '{"temperature": 85, "vibration": 2.5, "pressure": 80}'
```

---

## Technical Deep Dive

### Feature Engineering Pipeline
The API automatically calculates 80+ features from 3 raw sensor values:

1. **Rolling Statistics** (36 features)
   - 6h, 12h, 24h windows
   - Mean, std, min, max for each

2. **Lag Features** (18 features)
   - 1h, 2h, 3h, 6h, 12h, 24h lags

3. **Rate of Change** (9 features)
   - 1h, 6h, 24h differencing

4. **Interaction Features** (4 features)
   - Temperature/pressure ratio
   - Vibration×temperature product
   - Combined stress indicator

5. **Statistical Features** (9 features)
   - Exponential moving average
   - Z-scores
   - Cumulative sums

6. **Time Features** (7 features)
   - Hour, day, month
   - Weekend indicator
   - Cyclical encoding

### Model Selection Strategy
We optimized for **recall** because:
- False negatives (missed failures) are costly
- Unplanned downtime costs $10,000+/hour
- A false alarm (unnecessary inspection) costs ~$500
- Better to over-predict than under-predict

### Scaling Strategy
StandardScaler is used because:
- Features have different scales (temp: 60-90, vibration: 0.3-3.0)
- Many ML algorithms assume normalized features
- Scaler is saved and reused for consistency

---

## Demo Scripts

### Demo 1: Quick API Test
```python
import requests
print("Testing API...")
r = requests.get('http://localhost:5000/health')
print(f"Status: {r.json()['status']}")
```

### Demo 2: Normal vs Failure Prediction
```python
import requests

# Normal equipment
normal = requests.post('http://localhost:5000/predict/raw', 
    json={'temperature': 65, 'vibration': 0.5, 'pressure': 100})
print(f"Normal: {normal.json()['risk_level']}")

# Degraded equipment
degraded = requests.post('http://localhost:5000/predict/raw',
    json={'temperature': 85, 'vibration': 2.5, 'pressure': 80})
print(f"Degraded: {degraded.json()['risk_level']}")
```

### Demo 3: Degradation Timeline
```python
import requests

for temp in range(65, 91, 5):
    vib = 0.5 + (temp - 65) * 0.1
    pres = 100 - (temp - 65) * 1
    
    r = requests.post('http://localhost:5000/predict/raw',
        json={'temperature': temp, 'vibration': vib, 'pressure': pres})
    
    data = r.json()
    print(f"T={temp}°C → {data['risk_level']} ({data['failure_probability']:.2f})")
```

---

## Troubleshooting

### "Model not loaded" Error
**Cause**: Model files not found
**Solution**: Run `python week3_modeling.py` first

### "Connection refused" Error
**Cause**: API server not running
**Solution**: Start with `python week4_deployment.py`

### "Port already in use" Error
**Cause**: Another application using port 5000
**Solution**: 
```python
# In week4_deployment.py, change:
app.run(port=5001)  # Use different port
```

### SMOTE Memory Error
**Cause**: Large dataset + limited RAM
**Solution**: 
```python
# Use RandomUnderSampler instead
from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
```

### Import Errors
**Solution**: Install missing packages
```bash
pip install xgboost lightgbm imbalanced-learn Flask Flask-CORS
```

---

## Q&A Preparation

### Expected Questions & Answers

**Q: Why did you choose XGBoost over other models?**
A: We trained 4 models and evaluated them on multiple metrics. XGBoost achieved the best recall (91%), which is critical for predictive maintenance where missing failures is costly.

**Q: How does SMOTE work?**
A: SMOTE creates synthetic minority class samples by interpolating between existing minority samples and their nearest neighbors. This balances the dataset without losing information.

**Q: Why optimize for recall instead of accuracy?**
A: In predictive maintenance, the cost of missing a failure (false negative) is much higher than a false alarm. Recall measures what percentage of actual failures we catch.

**Q: How does the API calculate features from raw data?**
A: The `/predict/raw` endpoint automatically calculates 80+ features including rolling statistics, lag values, rate of change, and interaction terms from just 3 sensor values.

**Q: What would you do differently in production?**
A: I would add:
- Model monitoring for drift detection
- A/B testing framework
- Automated retraining pipeline
- Load balancing for high availability
- Logging and alerting system

**Q: How did you handle class imbalance?**
A: We used SMOTE (Synthetic Minority Over-sampling Technique) to balance the training data. Before SMOTE we had ~95% normal and ~5% failure; after SMOTE we have 50/50.

**Q: What's the latency of the API?**
A: Typical response time is 50-100ms for single predictions, which includes feature calculation and model inference.

---

## Files Reference

| File | Description | Week |
|------|-------------|------|
| `week3_modeling.py` | Model training script | 3 |
| `week4_deployment.py` | Flask API server | 4 |
| `test_api.py` | API test suite | 4 |
| `requirements_week3_4.txt` | Dependencies | 3-4 |
| `best_model.pkl` | Trained model | 3 |
| `scaler.pkl` | Feature scaler | 3 |
| `feature_columns.json` | Feature names | 3 |
| `model_info.json` | Model metadata | 3 |
| `model_comparison.csv` | Results table | 3 |
| `week3_modeling_results.png` | Visualizations | 3 |

---

## Quick Commands Summary

```bash
# Install dependencies
pip install xgboost lightgbm imbalanced-learn Flask Flask-CORS requests

# Train models (Week 3)
python week3_modeling.py

# Start API (Week 4)
python week4_deployment.py

# Test API (new terminal)
python test_api.py

# Quick API test
curl http://localhost:5000/health
```

---

**🎉 Congratulations! You've built a complete ML system from data to deployment!**

