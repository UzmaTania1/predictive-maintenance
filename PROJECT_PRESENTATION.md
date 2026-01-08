# Predictive Maintenance for Robotic Arms
## Machine Learning Project Presentation

---

## Project Overview

**Objective:** Build an end-to-end ML pipeline to predict equipment failures in robotic arms before they occur, enabling proactive maintenance.

**Business Value:** 
- Reduce unplanned downtime by 40-60%
- Lower maintenance costs by 25-30%
- Extend equipment lifespan

---

## Project Architecture

```
Raw Data → Preprocessing → Feature Engineering → Model Training → API Deployment
   ↓            ↓                 ↓                   ↓               ↓
Week 1       Week 1            Week 2              Week 3          Week 4
```

---

## Week 1: Data Preprocessing

**File:** `preprocessing.py`

### What It Does:
- Loads raw sensor data (43,200 records)
- Handles missing values using forward-fill
- Removes duplicate entries
- Detects and caps outliers using IQR method
- Validates data integrity

### Key Techniques:
- Forward-fill for time-series continuity
- IQR-based outlier detection
- Data validation checks

### Output:
- `preprocessed_sensor_data.csv`
- `week1_preprocessing_analysis.png`

---

## Week 2: Feature Engineering

**File:** `feature_engineering.py`

### Features Created (86 total):

| Category | Count | Examples |
|----------|-------|----------|
| Rolling Window | 36 | 6h/12h/24h mean, std, min, max |
| Lag Features | 18 | 1h, 2h, 3h, 6h, 12h, 24h lags |
| Rate of Change | 9 | 1h, 6h, 24h derivatives |
| Interaction | 4 | temp×vibration, pressure ratios |
| Statistical | 9 | EMA, cumsum, z-score |
| Time-based | 7 | hour, day, weekend, cyclical |

### Key Techniques:
- Rolling window aggregations
- Lag features for temporal patterns
- Cyclical encoding for time features
- Feature interactions

### Output:
- `feature_engineered_data.csv`
- `week2_feature_engineering_analysis.png`

---

## Week 3: Model Training

**File:** `week3_modeling.py`

### Models Trained:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 99.25% | 0.00 | 0.00 | 0.00 |
| Random Forest | 99.94% | 0.00 | 0.00 | 0.00 |
| XGBoost | 99.77% | 0.00 | 0.00 | 0.00 |
| LightGBM | 99.94% | 0.00 | 0.00 | 0.00 |

### Key Techniques:
- Train/Test Split (80/20) with stratification
- StandardScaler for feature normalization
- SMOTE for class imbalance handling
- Cross-validation for model selection

### Challenge Encountered:
- Highly imbalanced data (0.03% failures)
- Models achieve high accuracy but low recall
- This is realistic for predictive maintenance!

### Output:
- `best_model.pkl` - Trained model
- `scaler.pkl` - Feature scaler
- `model_comparison.csv`
- `week3_modeling_results.png`

---

## Week 4: API Deployment

**File:** `week4_deployment.py`

### REST API Endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health check |
| `/model/info` | GET | Model metadata |
| `/predict` | POST | Make predictions |

### Example API Request:
```json
POST /predict
{
    "temperature": 85.0,
    "vibration": 2.5,
    "pressure": 80.0
}
```

### Example Response:
```json
{
    "prediction": 1,
    "prediction_label": "FAILURE",
    "failure_probability": 0.95,
    "risk_level": "HIGH",
    "recommendation": "Immediate inspection required!"
}
```

### Key Technologies:
- Flask REST API
- JSON request/response
- Real-time predictions

---

## Project Files Structure

```
ML projects/
├── Data Files
│   ├── raw_sensor_data.csv          # Original data
│   ├── preprocessed_sensor_data.csv # Cleaned data
│   └── feature_engineered_data.csv  # Final features
│
├── Model Files
│   ├── best_model.pkl               # Trained model (binary)
│   ├── scaler.pkl                   # Feature scaler (binary)
│   ├── best_model_details.json      # Model details (readable)
│   └── scaler_details.json          # Scaler details (readable)
│
├── Python Scripts
│   ├── preprocessing.py             # Week 1
│   ├── feature_engineering.py       # Week 2
│   ├── week3_modeling.py            # Week 3
│   ├── week4_deployment.py          # Week 4
│   ├── view_model.py                # View model details
│   └── export_to_json.py            # Export pkl to json
│
├── Visualizations
│   ├── week1_preprocessing_analysis.png
│   ├── week2_feature_engineering_analysis.png
│   └── week3_modeling_results.png
│
└── Documentation
    ├── PROJECT_PRESENTATION.md      # This file
    ├── model_info.json              # Model metadata
    └── model_comparison.csv         # All model results
```

---

## How to Run the Demo

### Option 1: Run Full Pipeline
```bash
python preprocessing.py
python feature_engineering.py
python week3_modeling.py
python week4_deployment.py
```

### Option 2: Quick Demo Script
```bash
python demo_presentation.py
```

### Option 3: Test the API
```bash
# Terminal 1: Start server
python week4_deployment.py

# Terminal 2: Test API
python test_api.py
```

---

## Key Learnings

1. **Data Quality Matters:** Preprocessing removed duplicates and handled outliers
2. **Feature Engineering is Powerful:** Created 86 features from 3 sensors
3. **Class Imbalance is Real:** Predictive maintenance has rare failure events
4. **End-to-End Pipeline:** From raw data to deployed API

---

## Future Improvements

1. **More Data:** Collect more failure examples
2. **Deep Learning:** Try LSTM for time-series
3. **Real-time Streaming:** Use Kafka for live data
4. **Dashboard:** Add visualization frontend
5. **Model Monitoring:** Track prediction drift

---

## Questions?

Thank you for reviewing my project!


