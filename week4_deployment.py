"""
=============================================================================
WEEK 4: API DEPLOYMENT
Predictive Maintenance REST API
=============================================================================

BEFORE RUNNING:
    1. Run week3_modeling.py first (creates the model files)
    2. Install Flask: pip install Flask Flask-CORS requests

TO START THE API:
    python week4_deployment.py

TO TEST THE API (in another terminal):
    python test_api.py
"""

# =============================================================================
# STEP 0: CHECK PACKAGES
# =============================================================================
import sys
import os

# Change to the directory where this script is located
# Flask REST API with /health, /model/info, and /predict endpoints
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print("=" * 60)
print("    WEEK 4: API DEPLOYMENT")
print("=" * 60)
print(f"Working directory: {os.getcwd()}")
print("\nChecking required packages...")

# Check Flask
try:
    from flask import Flask, request, jsonify
    print("[OK] Flask installed")
except ImportError:
    print("[X] Flask NOT installed!")
    print("  Run: pip install Flask")
    sys.exit(1)

try:
    from flask_cors import CORS
    print("[OK] Flask-CORS installed")
except ImportError:
    print("[--] Flask-CORS not installed (optional)")
    print("  Run: pip install Flask-CORS")
    CORS = None

# Core packages
try:
    import pandas as pd
    import numpy as np
    import pickle
    import json
    from datetime import datetime
    print("[OK] Core packages OK")
except ImportError as e:
    print(f"[X] Missing package: {e}")
    sys.exit(1)

print("[OK] All packages ready!")
print("=" * 60)

# =============================================================================
# LOAD MODEL FILES
# =============================================================================
print("\nLoading model files...")

MODEL_LOADED = False
model = None
scaler = None
feature_columns = []
model_info = {}

# Check if model files exist
required_files = ['best_model.pkl', 'scaler.pkl', 'feature_columns.json', 'model_info.json']
missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    print(f"\n[!] WARNING: Missing files: {missing_files}")
    print("  Run week3_modeling.py first to create these files!")
    print("\n  The API will start but predictions won't work.")
else:
    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("[OK] Loaded best_model.pkl")
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("[OK] Loaded scaler.pkl")
        
        with open('feature_columns.json', 'r') as f:
            feature_columns = json.load(f)
        print(f"[OK] Loaded {len(feature_columns)} feature columns")
        
        with open('model_info.json', 'r') as f:
            model_info = json.load(f)
        print(f"[OK] Model: {model_info.get('model_name', 'Unknown')}")
        
        MODEL_LOADED = True
        print("\n[OK] All model files loaded successfully!")
        
    except Exception as e:
        print(f"\n[X] Error loading models: {e}")
        print("  Run week3_modeling.py first!")

# =============================================================================
# CREATE FLASK APP
# =============================================================================
app = Flask(__name__)
if CORS:
    CORS(app)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_risk_level(probability):
    """Convert probability to risk level"""
    if probability < 0.3:
        return "LOW", "[GREEN]"
    elif probability < 0.7:
        return "MEDIUM", "[YELLOW]"
    else:
        return "HIGH", "[RED]"

def calculate_features(sensor_data):
    """Calculate basic features from raw sensor data"""
    df = pd.DataFrame([sensor_data])
    
    # Add basic features if not present
    sensors = ['temperature', 'vibration', 'pressure']
    
    for sensor in sensors:
        if sensor in df.columns:
            val = df[sensor].iloc[0]
            # Rolling features (use same value for single reading)
            for window in [6, 12, 24]:
                df[f'{sensor}_rolling_mean_{window}h'] = val
                df[f'{sensor}_rolling_std_{window}h'] = 0
                df[f'{sensor}_rolling_min_{window}h'] = val
                df[f'{sensor}_rolling_max_{window}h'] = val
            
            # Lag features
            for lag in [1, 2, 3, 6, 12, 24]:
                df[f'{sensor}_lag_{lag}h'] = val
            
            # Rate of change
            df[f'{sensor}_roc_1h'] = 0
            df[f'{sensor}_roc_6h'] = 0
            df[f'{sensor}_roc_24h'] = 0
            
            # Statistical
            df[f'{sensor}_ema'] = val
            df[f'{sensor}_cumsum'] = val
            df[f'{sensor}_zscore'] = 0
    
    # Interaction features
    if 'temperature' in df.columns and 'pressure' in df.columns:
        df['temp_pressure_ratio'] = df['temperature'] / (df['pressure'] + 0.001)
    if 'temperature' in df.columns and 'vibration' in df.columns:
        df['temp_vibration_product'] = df['temperature'] * df['vibration']
    if 'vibration' in df.columns and 'pressure' in df.columns:
        df['vibration_pressure_ratio'] = df['vibration'] / (df['pressure'] + 0.001)
    if all(s in df.columns for s in sensors):
        df['combined_stress'] = df['temperature']*0.4 + df['vibration']*10*0.4 + df['pressure']*5*0.2
    
    # Time features
    df['hour'] = 12
    df['day_of_week'] = 0
    df['day_of_month'] = 1
    df['month'] = 1
    df['is_weekend'] = 0
    df['hour_sin'] = 0
    df['hour_cos'] = 1
    
    return df

def prepare_for_prediction(data):
    """Prepare data for model prediction"""
    df = pd.DataFrame(columns=feature_columns)
    
    for col in feature_columns:
        if col in data.columns:
            df[col] = data[col].values
        else:
            df[col] = 0
    
    df = df.fillna(0)
    df = df.replace([np.inf, -np.inf], 0)
    
    return df

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.route('/')
def home():
    """API Documentation"""
    return jsonify({
        "service": "Predictive Maintenance API",
        "version": "1.0",
        "status": "healthy" if MODEL_LOADED else "no model loaded",
        "endpoints": {
            "GET /": "This documentation",
            "GET /health": "Health check",
            "GET /model/info": "Model information",
            "POST /predict": "Make prediction from raw sensor data"
        },
        "example": {
            "endpoint": "POST /predict",
            "body": {
                "temperature": 75.0,
                "vibration": 1.2,
                "pressure": 95.0
            }
        }
    })

@app.route('/health')
def health():
    """Health check"""
    return jsonify({
        "status": "healthy" if MODEL_LOADED else "degraded",
        "model_loaded": MODEL_LOADED,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/model/info')
def model_information():
    """Get model information"""
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run week3_modeling.py first."}), 503
    
    return jsonify({
        "model_name": model_info.get('model_name', 'Unknown'),
        "metrics": model_info.get('metrics', {}),
        "feature_count": len(feature_columns),
        "training_date": model_info.get('training_date', 'Unknown')
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a prediction from sensor data
    
    Expected JSON:
    {
        "temperature": 75.0,
        "vibration": 1.2,
        "pressure": 95.0
    }
    """
    if not MODEL_LOADED:
        return jsonify({
            "error": "Model not loaded",
            "solution": "Run week3_modeling.py first to train the model"
        }), 503
    
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "error": "No data provided",
                "example": {"temperature": 75.0, "vibration": 1.2, "pressure": 95.0}
            }), 400
        
        # Calculate features
        features_df = calculate_features(data)
        
        # Prepare for prediction
        X = prepare_for_prediction(features_df)
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        prediction = int(model.predict(X_scaled)[0])
        probability = float(model.predict_proba(X_scaled)[0][1])
        
        # Get risk level
        risk_level, risk_icon = get_risk_level(probability)
        
        # Build response
        response = {
            "prediction": prediction,
            "prediction_label": "FAILURE" if prediction == 1 else "NORMAL",
            "failure_probability": round(probability, 4),
            "risk_level": risk_level,
            "risk_icon": risk_icon,
            "input_values": {
                "temperature": data.get('temperature'),
                "vibration": data.get('vibration'),
                "pressure": data.get('pressure')
            },
            "recommendation": get_recommendation(risk_level),
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "tip": "Make sure to send JSON with temperature, vibration, pressure"
        }), 500

def get_recommendation(risk_level):
    """Get maintenance recommendation"""
    if risk_level == "LOW":
        return "Equipment operating normally. Continue regular maintenance."
    elif risk_level == "MEDIUM":
        return "Elevated risk detected. Schedule inspection within 48 hours."
    else:
        return "HIGH RISK! Immediate inspection required!"

# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("    STARTING API SERVER")
    print("=" * 60)
    print("""
    Server URL: http://localhost:5000
    
    Endpoints:
      GET  http://localhost:5000/          - Documentation
      GET  http://localhost:5000/health    - Health check
      GET  http://localhost:5000/model/info - Model info
      POST http://localhost:5000/predict   - Make prediction
    
    Test with:
      curl http://localhost:5000/health
    
    Or run: python test_api.py
    
    Press Ctrl+C to stop the server
    """)
    print("=" * 60 + "\n")
    
    app.run(host='127.0.0.1', port=5000, debug=True)
