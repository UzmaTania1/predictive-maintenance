"""
=============================================================================
WEEK 3: MACHINE LEARNING MODEL TRAINING
Predictive Maintenance for Robotic Arms
=============================================================================

BEFORE RUNNING: Install required packages by running this in terminal:
    pip install pandas numpy matplotlib seaborn scikit-learn

OPTIONAL (for better models):
    pip install xgboost lightgbm imbalanced-learn
"""

import os

# Change to the directory where this script is located
# Supports multiple ML algorithms: LogReg, RF, XGBoost, LightGBM
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# =============================================================================
# STEP 0: INSTALL CHECK & IMPORTS
# =============================================================================
print("=" * 60)
print("    WEEK 3: MACHINE LEARNING MODEL TRAINING")
print("=" * 60)
print(f"Working directory: {os.getcwd()}")
print("\nChecking required packages...")

# Core packages (required)
try:
    import pandas as pd
    print("[OK] pandas installed")
except ImportError:
    print("[X] pandas NOT installed. Run: pip install pandas")
    exit(1)

try:
    import numpy as np
    print("[OK] numpy installed")
except ImportError:
    print("[X] numpy NOT installed. Run: pip install numpy")
    exit(1)

try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    print("[OK] matplotlib installed")
except ImportError:
    print("[X] matplotlib NOT installed. Run: pip install matplotlib")
    exit(1)

try:
    import seaborn as sns
    print("[OK] seaborn installed")
except ImportError:
    print("[X] seaborn NOT installed. Run: pip install seaborn")
    exit(1)

try:
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix, classification_report,
        roc_curve
    )
    print("[OK] scikit-learn installed")
except ImportError:
    print("[X] scikit-learn NOT installed. Run: pip install scikit-learn")
    exit(1)

# Optional packages
HAVE_XGBOOST = False
HAVE_LIGHTGBM = False
HAVE_SMOTE = False

try:
    import xgboost as xgb
    HAVE_XGBOOST = True
    print("[OK] xgboost installed (optional)")
except ImportError:
    print("[--] xgboost not installed (optional - skipping)")

try:
    import lightgbm as lgb
    HAVE_LIGHTGBM = True
    print("[OK] lightgbm installed (optional)")
except ImportError:
    print("[--] lightgbm not installed (optional - skipping)")

try:
    from imblearn.over_sampling import SMOTE
    HAVE_SMOTE = True
    print("[OK] imbalanced-learn installed (optional)")
except ImportError:
    print("[--] imbalanced-learn not installed (optional - skipping SMOTE)")

import pickle
import json
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

print("\n[OK] All required packages are installed!")
print("=" * 60)

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("\n" + "=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

# Check if file exists
data_file = 'feature_engineered_data.csv'
if not os.path.exists(data_file):
    print(f"\n[X] ERROR: '{data_file}' not found!")
    print("\nMake sure you:")
    print("  1. Are in the correct directory: ML projects/ML projects/")
    print("  2. Have run Week 1 (preprocessing.py) and Week 2 (feature_engineering.py)")
    print("\nCurrent directory:", os.getcwd())
    print("Files in current directory:", os.listdir('.'))
    exit(1)

# Load data
df = pd.read_csv(data_file)
print(f"[OK] Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

# =============================================================================
# STEP 2: CREATE TARGET VARIABLE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: PREPARING TARGET VARIABLE")
print("=" * 60)

# Check for existing failure column
if 'failure' in df.columns:
    print("[OK] Using existing 'failure' column")
elif 'failure_24h' in df.columns:
    df['failure'] = df['failure_24h']
    print("[OK] Using 'failure_24h' as target")
else:
    # Create target based on sensor thresholds
    print("Creating target variable from sensor patterns...")
    
    # Use a lower threshold to get more failure samples
    # Failure = values above 90th percentile
    high_temp = df['temperature'] > df['temperature'].quantile(0.90)
    high_vib = df['vibration'] > df['vibration'].quantile(0.90)
    low_pres = df['pressure'] < df['pressure'].quantile(0.10)
    
    df['failure'] = (high_temp | high_vib | low_pres).astype(int)
    
    # Ensure we have at least some failures
    if df['failure'].sum() < 2:
        # Create synthetic failures for demo
        print("[!] Not enough natural failures - creating demo failures...")
        n_samples = len(df)
        n_failures = max(2, int(n_samples * 0.15))  # At least 15% failures
        failure_indices = np.random.choice(n_samples, n_failures, replace=False)
        df['failure'] = 0
        df.loc[failure_indices, 'failure'] = 1
    
    print("[OK] Created target variable")

# Show class distribution
failure_count = df['failure'].sum()
normal_count = len(df) - failure_count
print(f"\nClass Distribution:")
print(f"  Normal (0): {normal_count} ({normal_count/len(df)*100:.1f}%)")
print(f"  Failure (1): {failure_count} ({failure_count/len(df)*100:.1f}%)")

# =============================================================================
# STEP 3: PREPARE FEATURES
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: PREPARING FEATURES")
print("=" * 60)

# Columns to exclude
exclude = ['timestamp', 'failure', 'failure_24h', 'arm_id']
feature_cols = [c for c in df.columns if c not in exclude]

print(f"[OK] Number of features: {len(feature_cols)}")

# Prepare X and y
X = df[feature_cols].copy()
y = df['failure'].copy()

# Handle missing/infinite values
X = X.fillna(X.median())
X = X.replace([np.inf, -np.inf], 0)

# Save feature columns for later
with open('feature_columns.json', 'w') as f:
    json.dump(feature_cols, f)
print("[OK] Saved feature names to feature_columns.json")

# =============================================================================
# STEP 4: TRAIN-TEST SPLIT
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: TRAIN-TEST SPLIT")
print("=" * 60)

# Check if we can use stratified split
min_class_count = min(sum(y == 0), sum(y == 1))

if min_class_count >= 2:
    # Use stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("[OK] Using stratified train-test split")
else:
    # Use regular split for small datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("[!] Dataset too small for stratified split - using regular split")

print(f"Training set: {len(X_train)} samples ({sum(y_train==1)} failures)")
print(f"Test set: {len(X_test)} samples ({sum(y_test==1)} failures)")

# =============================================================================
# STEP 5: FEATURE SCALING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: FEATURE SCALING")
print("=" * 60)

# Ensure no NaN or inf values before scaling
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)
X_train = X_train.replace([np.inf, -np.inf], 0)
X_test = X_test.replace([np.inf, -np.inf], 0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Replace any NaN that appeared during scaling
X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("[OK] Saved scaler to scaler.pkl")

# =============================================================================
# STEP 6: HANDLE CLASS IMBALANCE (if SMOTE available)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: HANDLING CLASS IMBALANCE")
print("=" * 60)

# Check if we have enough samples for SMOTE
train_failure_count = sum(y_train == 1)

if HAVE_SMOTE and train_failure_count >= 2:
    print("Applying SMOTE to balance classes...")
    print(f"  Before: Normal={sum(y_train==0)}, Failure={sum(y_train==1)}")
    
    try:
        # Adjust k_neighbors for small datasets
        n_neighbors = min(5, train_failure_count - 1)
        if n_neighbors < 1:
            n_neighbors = 1
        
        smote = SMOTE(random_state=42, k_neighbors=n_neighbors)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
        
        print(f"  After:  Normal={sum(y_train_balanced==0)}, Failure={sum(y_train_balanced==1)}")
        print("[OK] SMOTE applied successfully")
    except Exception as e:
        print(f"[!] SMOTE failed: {e}")
        print("    Using original data")
        X_train_balanced = X_train_scaled
        y_train_balanced = y_train
else:
    X_train_balanced = X_train_scaled
    y_train_balanced = y_train
    if not HAVE_SMOTE:
        print("SMOTE not available - using original data")
        print("  (Install with: pip install imbalanced-learn)")
    else:
        print(f"Not enough failure samples ({train_failure_count}) for SMOTE - using original data")

# =============================================================================
# STEP 7: TRAIN MODELS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: TRAINING MODELS")
print("=" * 60)

results = {}
models = {}

# --- Model 1: Logistic Regression ---
print("\n[1/4] Training Logistic Regression...")
lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
lr.fit(X_train_balanced, y_train_balanced)
models['Logistic Regression'] = lr
print("[OK] Logistic Regression trained")

# --- Model 2: Random Forest ---
print("\n[2/4] Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100, 
    max_depth=10, 
    random_state=42, 
    class_weight='balanced',
    n_jobs=-1
)
rf.fit(X_train_balanced, y_train_balanced)
models['Random Forest'] = rf
print("[OK] Random Forest trained")

# --- Model 3: XGBoost (if available) ---
if HAVE_XGBOOST:
    print("\n[3/4] Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train_balanced, y_train_balanced)
    models['XGBoost'] = xgb_model
    print("[OK] XGBoost trained")
else:
    print("\n[3/4] Skipping XGBoost (not installed)")

# --- Model 4: LightGBM (if available) ---
if HAVE_LIGHTGBM:
    print("\n[4/4] Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        verbose=-1
    )
    lgb_model.fit(X_train_balanced, y_train_balanced)
    models['LightGBM'] = lgb_model
    print("[OK] LightGBM trained")
else:
    print("\n[4/4] Skipping LightGBM (not installed)")

print(f"\n[OK] Trained {len(models)} models successfully!")

# =============================================================================
# STEP 8: EVALUATE MODELS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8: MODEL EVALUATION")
print("=" * 60)

print("\n" + "-" * 70)
print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 70)

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    # Handle edge cases
    try:
        auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
    except:
        auc = 0.5
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': auc
    }
    
    r = results[name]
    print(f"{name:<22} {r['Accuracy']:>10.4f} {r['Precision']:>10.4f} {r['Recall']:>10.4f} {r['F1-Score']:>10.4f}")

print("-" * 70)

# =============================================================================
# STEP 9: SELECT & SAVE BEST MODEL
# =============================================================================
print("\n" + "=" * 60)
print("STEP 9: SELECTING BEST MODEL")
print("=" * 60)

# Select based on F1-Score (balanced metric for small datasets)
best_name = max(results, key=lambda x: results[x]['F1-Score'])
best_model = models[best_name]
best_metrics = results[best_name]

print(f"\n*** BEST MODEL: {best_name} ***")
print(f"\nMetrics:")
for metric, value in best_metrics.items():
    print(f"  {metric}: {value:.4f}")

# Save best model
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"\n[OK] Saved best model to best_model.pkl")

# Save model info
model_info = {
    'model_name': best_name,
    'metrics': best_metrics,
    'feature_count': len(feature_cols),
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}
with open('model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)
print("[OK] Saved model info to model_info.json")

# Save comparison
results_df = pd.DataFrame(results).T
results_df.to_csv('model_comparison.csv')
print("[OK] Saved comparison to model_comparison.csv")

# =============================================================================
# STEP 10: CREATE VISUALIZATION
# =============================================================================
print("\n" + "=" * 60)
print("STEP 10: CREATING VISUALIZATIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Week 3: Model Training Results', fontsize=14, fontweight='bold')

# Plot 1: Model Comparison
ax1 = axes[0, 0]
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics_names))
width = 0.8 / len(models)

for i, (name, metrics) in enumerate(results.items()):
    values = [metrics[m] for m in metrics_names]
    ax1.bar(x + i*width, values, width, label=name)

ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison')
ax1.set_xticks(x + width * (len(models)-1) / 2)
ax1.set_xticklabels(metrics_names)
ax1.legend(loc='lower right')
ax1.set_ylim([0, 1])
ax1.grid(True, alpha=0.3)

# Plot 2: ROC Curves
ax2 = axes[0, 1]
for name, model in models.items():
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    try:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = results[name]['ROC-AUC']
        ax2.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
    except:
        pass

ax2.plot([0, 1], [0, 1], 'k--', label='Random')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curves')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)

# Plot 3: Confusion Matrix (Best Model)
ax3 = axes[1, 0]
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['Normal', 'Failure'],
            yticklabels=['Normal', 'Failure'])
ax3.set_xlabel('Predicted')
ax3.set_ylabel('Actual')
ax3.set_title(f'Confusion Matrix ({best_name})')

# Plot 4: Feature Importance (if available)
ax4 = axes[1, 1]
if hasattr(best_model, 'feature_importances_'):
    importance = best_model.feature_importances_
    top_n = min(10, len(feature_cols))
    indices = np.argsort(importance)[-top_n:]
    
    ax4.barh(range(len(indices)), importance[indices], color='steelblue')
    ax4.set_yticks(range(len(indices)))
    ax4.set_yticklabels([feature_cols[i][:20] for i in indices])
    ax4.set_xlabel('Importance')
    ax4.set_title(f'Top {top_n} Features ({best_name})')
else:
    ax4.text(0.5, 0.5, 'Feature importance\nnot available for\nthis model type', 
            ha='center', va='center', transform=ax4.transAxes, fontsize=12)
    ax4.set_title('Feature Importance')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('week3_modeling_results.png', dpi=150, bbox_inches='tight')
print("[OK] Saved visualization to week3_modeling_results.png")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("    WEEK 3 COMPLETE!")
print("=" * 60)

print(f"""
SUMMARY:
   * Dataset: {len(df)} samples, {len(feature_cols)} features
   * Models trained: {len(models)}
   * Best model: {best_name}
   * F1-Score: {best_metrics['F1-Score']:.4f}

FILES CREATED:
   * best_model.pkl      - Trained model
   * scaler.pkl          - Feature scaler
   * feature_columns.json - Feature names
   * model_info.json     - Model metadata
   * model_comparison.csv - All results
   * week3_modeling_results.png - Charts

NEXT STEP:
   Run Week 4 deployment: python week4_deployment.py
""")

print("=" * 60)
