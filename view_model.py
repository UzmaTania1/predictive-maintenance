"""
View Model Details - Opens and displays .pkl model files
Run this script to see your saved model information
"""

import pickle
import json
import os

print("=" * 60)
print("    MODEL VIEWER")
print("=" * 60)

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# Load the best model
model_file = 'best_model.pkl'
if os.path.exists(model_file):
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    
    print(f"\n[MODEL FILE]: {model_file}")
    print(f"[MODEL TYPE]: {type(model).__name__}")
    print(f"\n[MODEL PARAMETERS]:")
    print(f"  {model}")
    
    # Show model attributes if available
    if hasattr(model, 'classes_'):
        print(f"\n[CLASSES]: {model.classes_}")
    if hasattr(model, 'n_features_in_'):
        print(f"[NUMBER OF FEATURES]: {model.n_features_in_}")
    if hasattr(model, 'coef_'):
        print(f"[COEFFICIENTS SHAPE]: {model.coef_.shape}")
else:
    print(f"[X] Model file '{model_file}' not found!")

# Load model info
info_file = 'model_info.json'
if os.path.exists(info_file):
    with open(info_file, 'r') as f:
        info = json.load(f)
    
    print("\n" + "-" * 60)
    print("[MODEL METRICS]:")
    print("-" * 60)
    
    if 'metrics' in info:
        for metric, value in info['metrics'].items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")
    
    print(f"\n[TRAINING DATE]: {info.get('training_date', 'N/A')}")
    print(f"[FEATURE COUNT]: {info.get('feature_count', 'N/A')}")

# Load scaler info
scaler_file = 'scaler.pkl'
if os.path.exists(scaler_file):
    with open(scaler_file, 'rb') as f:
        scaler = pickle.load(f)
    print("\n" + "-" * 60)
    print("[SCALER]: scaler.pkl")
    print("-" * 60)
    print(f"  Type: {type(scaler).__name__}")
    print(f"  Features: {scaler.n_features_in_}")
    print(f"\n  First 5 feature means:")
    for i, mean in enumerate(scaler.mean_[:5]):
        print(f"    Feature {i+1}: mean={mean:.4f}, std={scaler.scale_[i]:.4f}")
    print(f"  ... and {len(scaler.mean_) - 5} more features")

# Load feature columns
features_file = 'feature_columns.json'
if os.path.exists(features_file):
    with open(features_file, 'r') as f:
        features = json.load(f)
    print("\n" + "-" * 60)
    print(f"[FEATURES] (Total: {len(features)}):")
    print("-" * 60)
    # Show first 10 features
    for i, feat in enumerate(features[:10]):
        print(f"  {i+1}. {feat}")
    if len(features) > 10:
        print(f"  ... and {len(features) - 10} more features")

print("\n" + "=" * 60)
print("    TIP: .pkl files are binary and can't be viewed in editors")
print("    Use this script to inspect saved models!")
print("=" * 60)

