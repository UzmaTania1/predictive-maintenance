import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Change to the directory where this script is located
# Enables running from VS Code debugger or any terminal location
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print("=" * 60)
print("WEEK 2: FEATURE ENGINEERING")
print("=" * 60)
print(f"Working directory: {os.getcwd()}")

# Load preprocessed data
df = pd.read_csv(os.path.join(script_dir, 'preprocessed_sensor_data.csv'))
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"\n Loaded preprocessed data: {df.shape}")
print(f"Original features: {list(df.columns)}")

# Create a copy for feature engineering
df_features = df.copy()

# STEP 1: Rolling Window Features
print("\n" + "=" * 60)
print("STEP 1: ROLLING WINDOW FEATURES")
print("=" * 60)

sensors = ['temperature', 'vibration', 'pressure']
windows = [6, 12, 24]  # 6h, 12h, 24h rolling windows

feature_count = 0

for sensor in sensors:
    for window in windows:
        # Rolling mean
        df_features[f'{sensor}_rolling_mean_{window}h'] = df_features[sensor].rolling(window=window, min_periods=1).mean()
        
        # Rolling standard deviation
        df_features[f'{sensor}_rolling_std_{window}h'] = df_features[sensor].rolling(window=window, min_periods=1).std()
        
        # Rolling min
        df_features[f'{sensor}_rolling_min_{window}h'] = df_features[sensor].rolling(window=window, min_periods=1).min()
        
        # Rolling max
        df_features[f'{sensor}_rolling_max_{window}h'] = df_features[sensor].rolling(window=window, min_periods=1).max()
        
        feature_count += 4
    
    print(f" {sensor}: Created {len(windows) * 4} rolling window features")

print(f"\nTotal rolling window features created: {feature_count}")

# STEP 2: Lag Features
print("\n" + "=" * 60)
print("STEP 2: LAG FEATURES (Time-shifted)")
print("=" * 60)

lags = [1, 2, 3, 6, 12, 24]  # 1h, 2h, 3h, 6h, 12h, 24h lags
lag_feature_count = 0

for sensor in sensors:
    for lag in lags:
        df_features[f'{sensor}_lag_{lag}h'] = df_features[sensor].shift(lag)
        lag_feature_count += 1
    
    print(f" {sensor}: Created {len(lags)} lag features")

print(f"\nTotal lag features created: {lag_feature_count}")

# STEP 3: Rate of Change Features
print("\n" + "=" * 60)
print("STEP 3: RATE OF CHANGE FEATURES")
print("=" * 60)

roc_feature_count = 0

for sensor in sensors:
    # 1-hour rate of change
    df_features[f'{sensor}_roc_1h'] = df_features[sensor].diff(1)
    
    # 6-hour rate of change
    df_features[f'{sensor}_roc_6h'] = df_features[sensor].diff(6)
    
    # 24-hour rate of change
    df_features[f'{sensor}_roc_24h'] = df_features[sensor].diff(24)
    
    roc_feature_count += 3
    print(f" {sensor}: Created 3 rate-of-change features")

print(f"\nTotal rate-of-change features created: {roc_feature_count}")

# STEP 4: Interaction Features
print("\n" + "=" * 60)
print("STEP 4: INTERACTION FEATURES")
print("=" * 60)

# Temperature-Pressure ratio
df_features['temp_pressure_ratio'] = df_features['temperature'] / (df_features['pressure'] + 1e-6)

# Temperature-Vibration product
df_features['temp_vibration_product'] = df_features['temperature'] * df_features['vibration']

# Vibration-Pressure ratio
df_features['vibration_pressure_ratio'] = df_features['vibration'] / (df_features['pressure'] + 1e-6)

# Combined stress indicator
df_features['combined_stress'] = (
    df_features['temperature'] * 0.4 + 
    df_features['vibration'] * 10 * 0.4 + 
    df_features['pressure'] * 5 * 0.2
)

interaction_feature_count = 4
print(f"[OK] Created {interaction_feature_count} interaction features")

# STEP 5: Statistical Features
print("\n" + "=" * 60)
print("STEP 5: STATISTICAL FEATURES (per sensor)")
print("=" * 60)

window = 24  # 24-hour window
stat_feature_count = 0

for sensor in sensors:
    # Exponential moving average
    df_features[f'{sensor}_ema'] = df_features[sensor].ewm(span=window, adjust=False).mean()
    
    # Cumulative sum
    df_features[f'{sensor}_cumsum'] = df_features[sensor].cumsum()
    
    # Z-score (standardized values)
    mean = df_features[sensor].rolling(window=window, min_periods=1).mean()
    std = df_features[sensor].rolling(window=window, min_periods=1).std()
    df_features[f'{sensor}_zscore'] = (df_features[sensor] - mean) / (std + 1e-6)
    
    stat_feature_count += 3
    print(f"[OK] {sensor}: Created 3 statistical features")

print(f"\nTotal statistical features created: {stat_feature_count}")

# STEP 6: Time-based Features
print("\n" + "=" * 60)
print("STEP 6: TIME-BASED FEATURES")
print("=" * 60)

df_features['hour'] = df_features['timestamp'].dt.hour
df_features['day_of_week'] = df_features['timestamp'].dt.dayofweek
df_features['day_of_month'] = df_features['timestamp'].dt.day
df_features['month'] = df_features['timestamp'].dt.month
df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)

# Cyclical encoding for hour
df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)

time_feature_count = 7
print(f"[OK] Created {time_feature_count} time-based features")

# Handle NaN values from lag/rolling operations
print("\n" + "=" * 60)
print("STEP 7: HANDLING NaN FROM FEATURE ENGINEERING")
print("=" * 60)

nan_before = df_features.isnull().sum().sum()
df_features = df_features.bfill().ffill()
nan_after = df_features.isnull().sum().sum()

print(f"NaN values before filling: {nan_before}")
print(f"NaN values after filling: {nan_after}")
print(f" All NaN values handled")

# Save feature-engineered data
df_features.to_csv(os.path.join(script_dir, 'feature_engineered_data.csv'), index=False)

# Summary
total_new_features = feature_count + lag_feature_count + roc_feature_count + interaction_feature_count + stat_feature_count + time_feature_count
original_features = len(sensors) + 2  # sensors + timestamp + failure

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETE!")
print("=" * 60)
print(f" Original features: {original_features}")
print(f" New features created: {total_new_features}")
print(f" Total features: {len(df_features.columns)}")
print(f"Dataset shape: {df_features.shape}")
print(f" Saved to: feature_engineered_data.csv")

# Generate visualizations
print("\n Generating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Week 2: Feature Engineering Analysis', fontsize=16, fontweight='bold')

# Plot 1: Original vs Rolling Mean (Temperature)
n_samples = min(500, len(df_features))
axes[0, 0].plot(df_features['timestamp'][:n_samples], df_features['temperature'][:n_samples], 
                label='Original', alpha=0.6, linewidth=1)
axes[0, 0].plot(df_features['timestamp'][:n_samples], df_features['temperature_rolling_mean_24h'][:n_samples], 
                label='24h Rolling Mean', linewidth=2)
axes[0, 0].set_title('Temperature: Original vs Rolling Mean')
axes[0, 0].set_xlabel('Timestamp')
axes[0, 0].set_ylabel('Temperature (C)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Lag Feature Correlation (with temperature if failure not available)
lag_features = [col for col in df_features.columns if 'lag' in col and 'temperature' in col]
if 'failure' in df_features.columns:
    correlation_with_target = df_features[lag_features + ['failure']].corr()['failure'].drop('failure')
    axes[0, 1].set_title('Temperature Lag Features: Correlation with Failure')
else:
    # Use temperature correlation with lag features instead
    correlation_with_target = df_features[lag_features + ['temperature']].corr()['temperature'].drop('temperature')
    axes[0, 1].set_title('Temperature Lag Features: Auto-correlation')
correlation_with_target.plot(kind='bar', ax=axes[0, 1], color='steelblue')
axes[0, 1].set_xlabel('Lag Feature')
axes[0, 1].set_ylabel('Correlation')
axes[0, 1].grid(True, alpha=0.3)
plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')

# Plot 3: Rate of Change Analysis
n_roc = min(1000, len(df_features))
axes[1, 0].plot(df_features['timestamp'][:n_roc], df_features['vibration_roc_1h'][:n_roc], 
                alpha=0.7, label='1h ROC')
axes[1, 0].plot(df_features['timestamp'][:n_roc], df_features['vibration_roc_6h'][:n_roc], 
                alpha=0.7, label='6h ROC')
axes[1, 0].set_title('Vibration: Rate of Change')
axes[1, 0].set_xlabel('Timestamp')
axes[1, 0].set_ylabel('Rate of Change (mm/s per hour)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Feature Categories Distribution
feature_categories = {
    'Rolling Window': feature_count,
    'Lag': lag_feature_count,
    'Rate of Change': roc_feature_count,
    'Interaction': interaction_feature_count,
    'Statistical': stat_feature_count,
    'Time-based': time_feature_count
}
categories = list(feature_categories.keys())
counts = list(feature_categories.values())
colors = plt.cm.Set3(range(len(categories)))
axes[1, 1].bar(categories, counts, color=colors, edgecolor='black')
axes[1, 1].set_title('Feature Categories Created')
axes[1, 1].set_xlabel('Feature Type')
axes[1, 1].set_ylabel('Number of Features')
axes[1, 1].grid(True, alpha=0.3, axis='y')
plt.setp(axes[1, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')

# Add value labels on bars
for i, (cat, count) in enumerate(zip(categories, counts)):
    axes[1, 1].text(i, count + 1, str(count), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'week2_feature_engineering_analysis.png'), dpi=300, bbox_inches='tight')
print(" Saved visualization: week2_feature_engineering_analysis.png")

print("\n" + "=" * 60)
print(" FEATURE SUMMARY:")
print("=" * 60)
print("\nFeature Categories:")
for category, count in feature_categories.items():
    print(f"  {category}: {count} features")
print(f"\nSample of new features:")
new_features = [col for col in df_features.columns if col not in df.columns]
print(new_features[:10])