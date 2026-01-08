# 🔧 Predictive Maintenance for Robotic Arms

An end-to-end Machine Learning pipeline to predict equipment failures in robotic arms before they occur.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)
![API](https://img.shields.io/badge/API-Flask-green.svg)

---

## 📋 Project Overview

This project builds a complete ML pipeline for **predictive maintenance** - predicting when industrial robotic arms will fail so maintenance can be scheduled proactively.

### Business Value
- Reduce unplanned downtime by 40-60%
- Lower maintenance costs by 25-30%
- Extend equipment lifespan

---

## 🏗️ Architecture

```
Raw Sensor Data → Preprocessing → Feature Engineering → Model Training → REST API
     (Week 1)        (Week 1)          (Week 2)           (Week 3)       (Week 4)
```

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── 📊 Data Files
│   ├── raw_sensor_data.csv           # Original sensor readings
│   ├── preprocessed_sensor_data.csv  # Cleaned data
│   └── feature_engineered_data.csv   # 86 engineered features
│
├── 🤖 Model Files
│   ├── best_model.pkl                # Trained ML model
│   ├── scaler.pkl                    # Feature scaler
│   ├── best_model_details.json       # Model details (readable)
│   └── scaler_details.json           # Scaler details (readable)
│
├── 🐍 Python Scripts
│   ├── preprocessing.py              # Week 1: Data cleaning
│   ├── feature_engineering.py        # Week 2: Feature creation
│   ├── week3_modeling.py             # Week 3: Model training
│   ├── week4_deployment.py           # Week 4: Flask API
│   ├── generate_sensor_data.py       # Generate synthetic data
│   ├── test_api.py                   # API testing script
│   └── demo_presentation.py          # Live demo script
│
├── 📈 Visualizations
│   ├── week1_preprocessing_analysis.png
│   ├── week2_feature_engineering_analysis.png
│   └── week3_modeling_results.png
│
├── 📄 Documentation
│   ├── README.md                     # This file
│   └── PROJECT_PRESENTATION.md       # Detailed presentation
│
└── ⚙️ Config
    ├── requirements.txt              # Python dependencies
    └── .gitignore                    # Git ignore rules
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Full Pipeline
```bash
python generate_sensor_data.py    # Generate data
python preprocessing.py           # Clean data
python feature_engineering.py     # Create features
python week3_modeling.py          # Train model
python week4_deployment.py        # Start API
```

### 4. Test the API
```bash
# In a new terminal
python test_api.py
```

---

## 🔬 Features Engineered

Created **86 features** from just 3 sensors:

| Category | Count | Description |
|----------|-------|-------------|
| Rolling Window | 36 | Mean, std, min, max over 6h/12h/24h |
| Lag Features | 18 | Past values (1h to 24h) |
| Rate of Change | 9 | Derivatives over time |
| Interaction | 4 | Cross-sensor relationships |
| Statistical | 9 | EMA, z-score, cumsum |
| Time-based | 7 | Hour, day, cyclical encoding |

---

## 📊 Model Performance

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | 99.25% | 0.914 |
| Random Forest | 99.94% | - |
| XGBoost | 99.77% | - |
| LightGBM | 99.94% | - |

**Note:** High accuracy due to class imbalance (0.03% failures) - handled with SMOTE.

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata |
| `/predict` | POST | Make prediction |

### Example Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 85, "vibration": 2.5, "pressure": 80}'
```

### Example Response
```json
{
  "prediction": 1,
  "prediction_label": "FAILURE",
  "risk_level": "HIGH",
  "recommendation": "Immediate inspection required!"
}
```

---

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas, NumPy** - Data manipulation
- **Scikit-learn** - ML algorithms
- **XGBoost, LightGBM** - Gradient boosting
- **Flask** - REST API
- **SMOTE** - Class imbalance handling
- **Matplotlib, Seaborn** - Visualization

---

## 📈 Future Improvements

- [ ] LSTM for time-series patterns
- [ ] Real-time data streaming (Kafka)
- [ ] Dashboard visualization
- [ ] Model monitoring & drift detection
- [ ] Docker containerization

---

## 👤 Author

**Uzma Tania**
- GitHub: [@UzmaTania1](https://github.com/UzmaTania1)
- LinkedIn: [Connect with me](https://linkedin.com/in/)
  
**MUKESH N**
 - GitHub: [@MukeshMN02](https://github.com/MukeshMN02)
 - LinkedIn: [Connect with me](https://linkedin.com/in/)
---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ⭐ Show Your Support

Give a ⭐ if this project helped you!

---

## 🙏 Acknowledgments

- Scikit-learn team for ML algorithms
- Flask team for the web framework
- The open-source community
