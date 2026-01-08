"""
=============================================================================
PREDICTIVE MAINTENANCE PROJECT - LIVE DEMO
Run this script to demonstrate the entire project to your mentor
=============================================================================
"""

import os
import time
import json
import pickle

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

def print_header(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def print_section(text):
    print("\n" + "-" * 50)
    print(f"  {text}")
    print("-" * 50)

def pause():
    print("\n>>> Press ENTER to continue...")
    try:
        input()
    except:
        pass  # Allow running without interaction

# =============================================================================
# INTRODUCTION
# =============================================================================
print_header("PREDICTIVE MAINTENANCE FOR ROBOTIC ARMS")
print("""
PROJECT OVERVIEW:
-----------------
This project builds an end-to-end Machine Learning pipeline to predict
equipment failures in robotic arms BEFORE they occur.

BUSINESS VALUE:
- Reduce unplanned downtime by 40-60%
- Lower maintenance costs by 25-30%  
- Extend equipment lifespan

PIPELINE:
Raw Data -> Preprocessing -> Feature Engineering -> Model Training -> API
 (Week 1)     (Week 1)          (Week 2)            (Week 3)       (Week 4)
""")
pause()

# =============================================================================
# WEEK 1: DATA PREPROCESSING
# =============================================================================
print_header("WEEK 1: DATA PREPROCESSING")

import pandas as pd

# Show raw data
print_section("Raw Sensor Data")
if os.path.exists('raw_sensor_data.csv'):
    raw_df = pd.read_csv('raw_sensor_data.csv')
    print(f"Records: {len(raw_df):,}")
    print(f"Columns: {list(raw_df.columns)}")
    print(f"\nSample data:")
    print(raw_df.head(3).to_string(index=False))
else:
    print("[!] raw_sensor_data.csv not found")

# Show preprocessed data
print_section("After Preprocessing")
if os.path.exists('preprocessed_sensor_data.csv'):
    clean_df = pd.read_csv('preprocessed_sensor_data.csv')
    print(f"Records: {len(clean_df):,}")
    print(f"Missing values: {clean_df.isnull().sum().sum()}")
    print(f"\nKey statistics:")
    print(clean_df.describe().round(2).to_string())
else:
    print("[!] preprocessed_sensor_data.csv not found")

print("""
KEY PREPROCESSING STEPS:
1. Forward-fill missing values (time-series appropriate)
2. Remove duplicate records
3. Cap outliers using IQR method
4. Validate data integrity
""")
pause()

# =============================================================================
# WEEK 2: FEATURE ENGINEERING
# =============================================================================
print_header("WEEK 2: FEATURE ENGINEERING")

print_section("Features Created")
if os.path.exists('feature_columns.json'):
    with open('feature_columns.json', 'r') as f:
        features = json.load(f)
    
    print(f"Total Features: {len(features)}")
    print("""
FEATURE CATEGORIES:
+------------------+-------+----------------------------------+
| Category         | Count | Examples                         |
+------------------+-------+----------------------------------+
| Rolling Window   |  36   | mean, std, min, max (6h/12h/24h) |
| Lag Features     |  18   | 1h, 2h, 3h, 6h, 12h, 24h lags    |
| Rate of Change   |   9   | Derivatives over time            |
| Interaction      |   4   | temp*vibration, pressure ratios  |
| Statistical      |   9   | EMA, cumsum, z-score             |
| Time-based       |   7   | hour, day, weekend, cyclical     |
+------------------+-------+----------------------------------+
    """)
    print("Sample features:")
    for i, feat in enumerate(features[:10]):
        print(f"  {i+1}. {feat}")
    print(f"  ... and {len(features)-10} more")
else:
    print("[!] feature_columns.json not found")
pause()

# =============================================================================
# WEEK 3: MODEL TRAINING
# =============================================================================
print_header("WEEK 3: MODEL TRAINING")

print_section("Model Comparison")
if os.path.exists('model_comparison.csv'):
    results_df = pd.read_csv('model_comparison.csv', index_col=0)
    print(results_df.round(4).to_string())
else:
    print("[!] model_comparison.csv not found")

print_section("Best Model Selected")
if os.path.exists('model_info.json'):
    with open('model_info.json', 'r') as f:
        model_info = json.load(f)
    
    print(f"Model: {model_info['model_name']}")
    print(f"Training Date: {model_info['training_date']}")
    print(f"\nPerformance Metrics:")
    for metric, value in model_info['metrics'].items():
        print(f"  {metric}: {value:.4f}")
else:
    print("[!] model_info.json not found")

print("""
KEY ML TECHNIQUES:
1. Train/Test Split (80/20) with stratification
2. StandardScaler for feature normalization
3. SMOTE for handling class imbalance
4. Multiple algorithms compared (LR, RF, XGBoost, LightGBM)
""")
pause()

# =============================================================================
# WEEK 4: API DEPLOYMENT
# =============================================================================
print_header("WEEK 4: API DEPLOYMENT")

print("""
REST API ENDPOINTS:
+----------------+--------+---------------------------+
| Endpoint       | Method | Description               |
+----------------+--------+---------------------------+
| /health        | GET    | Server health check       |
| /model/info    | GET    | Model metadata            |
| /predict       | POST   | Make failure predictions  |
+----------------+--------+---------------------------+

EXAMPLE API REQUEST:
--------------------
POST /predict
Content-Type: application/json

{
    "temperature": 85.0,
    "vibration": 2.5,
    "pressure": 80.0
}

EXAMPLE RESPONSE:
-----------------
{
    "prediction": 1,
    "prediction_label": "FAILURE",
    "failure_probability": 0.95,
    "risk_level": "HIGH",
    "risk_icon": "[RED]",
    "recommendation": "Immediate inspection required!"
}
""")

print_section("Live Prediction Demo")
print("Loading model and making sample predictions...\n")

if os.path.exists('best_model.pkl') and os.path.exists('scaler.pkl'):
    import numpy as np
    
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_columns.json', 'r') as f:
        feature_cols = json.load(f)
    
    # Test cases
    test_cases = [
        {"name": "Normal Operation", "temp": 65, "vib": 0.5, "pres": 100},
        {"name": "Elevated Readings", "temp": 80, "vib": 1.5, "pres": 85},
        {"name": "Critical Condition", "temp": 95, "vib": 3.0, "pres": 70},
    ]
    
    for case in test_cases:
        # Create feature vector (simplified - using base values)
        features = np.zeros(len(feature_cols))
        features[0] = case["vib"]   # vibration
        features[1] = case["temp"]  # temperature
        features[2] = case["pres"]  # pressure
        
        # Scale and predict
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        risk = "HIGH" if probability > 0.5 else "LOW"
        icon = "[RED]" if probability > 0.5 else "[GREEN]"
        
        print(f"  {case['name']}:")
        print(f"    Input: temp={case['temp']}C, vibration={case['vib']}, pressure={case['pres']}")
        print(f"    Prediction: {'FAILURE' if prediction else 'NORMAL'}")
        print(f"    Risk Level: {risk} {icon}")
        print()
else:
    print("[!] Model files not found")

pause()

# =============================================================================
# PROJECT FILES
# =============================================================================
print_header("PROJECT FILES SUMMARY")

files_info = [
    ("DATA FILES", [
        ("raw_sensor_data.csv", "Original sensor data"),
        ("preprocessed_sensor_data.csv", "Cleaned data"),
        ("feature_engineered_data.csv", "Final features (86 columns)"),
    ]),
    ("MODEL FILES", [
        ("best_model.pkl", "Trained ML model"),
        ("scaler.pkl", "Feature scaler"),
        ("best_model_details.json", "Model details (readable)"),
        ("scaler_details.json", "Scaler details (readable)"),
    ]),
    ("PYTHON SCRIPTS", [
        ("preprocessing.py", "Week 1 - Data cleaning"),
        ("feature_engineering.py", "Week 2 - Feature creation"),
        ("week3_modeling.py", "Week 3 - Model training"),
        ("week4_deployment.py", "Week 4 - API server"),
    ]),
    ("VISUALIZATIONS", [
        ("week1_preprocessing_analysis.png", "Preprocessing charts"),
        ("week2_feature_engineering_analysis.png", "Feature charts"),
        ("week3_modeling_results.png", "Model comparison charts"),
    ]),
]

for category, files in files_info:
    print(f"\n{category}:")
    for filename, description in files:
        exists = "[OK]" if os.path.exists(filename) else "[--]"
        print(f"  {exists} {filename:<40} - {description}")

pause()

# =============================================================================
# CONCLUSION
# =============================================================================
print_header("PROJECT SUMMARY")

print("""
WHAT WAS BUILT:
---------------
- End-to-end ML pipeline for predictive maintenance
- Data preprocessing and feature engineering
- Multiple ML models trained and compared
- REST API for real-time predictions

KEY LEARNINGS:
--------------
1. Data Quality: Preprocessing is crucial for model performance
2. Feature Engineering: Created 86 features from just 3 sensors
3. Class Imbalance: Real-world maintenance data is highly imbalanced
4. Deployment: Models need APIs to be useful in production

TECHNOLOGIES USED:
------------------
- Python, Pandas, NumPy
- Scikit-learn, XGBoost, LightGBM
- Flask REST API
- SMOTE for imbalanced data

FUTURE IMPROVEMENTS:
--------------------
1. Collect more failure examples
2. Try LSTM for time-series patterns
3. Add real-time data streaming
4. Build monitoring dashboard
""")

print("\n" + "=" * 70)
print("  DEMO COMPLETE - THANK YOU!")
print("=" * 70)
print("\nTo start the live API server, run: python week4_deployment.py")
print("Then test with: python test_api.py")

