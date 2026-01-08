"""
Export .pkl files to readable JSON format
Run this after training to update the JSON files
"""

import pickle
import json
import os

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print("=" * 50)
print("EXPORTING PKL FILES TO JSON")
print("=" * 50)

# Export model details
print("\n[1] Exporting best_model.pkl...")
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

model_details = {
    'model_type': type(model).__name__,
    'parameters': str(model),
    'classes': model.classes_.tolist(),
    'number_of_features': int(model.n_features_in_),
    'coefficients_shape': list(model.coef_.shape),
    'coefficients': model.coef_[0].tolist(),
    'intercept': model.intercept_.tolist()
}

with open('best_model_details.json', 'w') as f:
    json.dump(model_details, f, indent=2)

print(f"    [OK] Created best_model_details.json")
print(f"    Model Type: {model_details['model_type']}")
print(f"    Features: {model_details['number_of_features']}")

# Export scaler details
print("\n[2] Exporting scaler.pkl...")
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_columns.json', 'r') as f:
    features = json.load(f)

scaler_details = {
    'scaler_type': type(scaler).__name__,
    'number_of_features': int(scaler.n_features_in_),
    'features': {}
}

for i, feat in enumerate(features):
    scaler_details['features'][feat] = {
        'mean': round(scaler.mean_[i], 6),
        'std': round(scaler.scale_[i], 6)
    }

with open('scaler_details.json', 'w') as f:
    json.dump(scaler_details, f, indent=2)

print(f"    [OK] Created scaler_details.json")
print(f"    Scaler Type: {scaler_details['scaler_type']}")
print(f"    Features: {scaler_details['number_of_features']}")

# Show model info
print("\n[3] Current Model Info:")
with open('model_info.json', 'r') as f:
    info = json.load(f)

print(f"    Model: {info['model_name']}")
print(f"    Training Date: {info['training_date']}")
print(f"    Accuracy: {info['metrics']['Accuracy']:.4f}")
print(f"    F1-Score: {info['metrics']['F1-Score']:.4f}")

print("\n" + "=" * 50)
print("EXPORT COMPLETE!")
print("=" * 50)
print("\nYou can now open in VS Code:")
print("  - best_model_details.json")
print("  - scaler_details.json")




