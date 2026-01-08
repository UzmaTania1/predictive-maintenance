import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Change to the directory where this script is located
# This ensures the script works from any directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print("=" * 60)
print(" DATA PREPROCESSING & CLEANING")
print("=" * 60)
print(f"Working directory: {os.getcwd()}")

# Load raw data
df = pd.read_csv('raw_sensor_data.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"\n Loaded raw data: {df.shape}")
print(f"Initial missing values:\n{df.isnull().sum()}")

# STEP 1: Handle Missing Values
print("\n" + "=" * 60)
print("STEP 1: HANDLING MISSING VALUES")
print("=" * 60)

# Forward fill method (appropriate for time-series sensor data)
df_cleaned = df.copy()
df_cleaned['temperature'] = df_cleaned['temperature'].fillna(method='ffill')
df_cleaned['vibration'] = df_cleaned['vibration'].fillna(method='ffill')
df_cleaned['pressure'] = df_cleaned['pressure'].fillna(method='ffill')

# Fill any remaining NaN with backward fill
df_cleaned = df_cleaned.fillna(method='bfill')

print(f" Missing values handled using forward-fill method")
print(f"Remaining missing values:\n{df_cleaned.isnull().sum()}")

# STEP 2: Remove Duplicates
print("\n" + "=" * 60)
print("STEP 2: REMOVING DUPLICATES")
print("=" * 60)

initial_rows = len(df_cleaned)
df_cleaned = df_cleaned.drop_duplicates(subset=['timestamp'], keep='first')
duplicates_removed = initial_rows - len(df_cleaned)

print(f"Removed {duplicates_removed} duplicate rows")
print(f"Dataset shape after deduplication: {df_cleaned.shape}")

# STEP 3: Outlier Detection & Handling (IQR Method)
print("\n" + "=" * 60)
print("STEP 3: OUTLIER DETECTION & HANDLING")
print("=" * 60)

def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = (data[column] < lower_bound) | (data[column] > upper_bound)
    return outliers, lower_bound, upper_bound

sensors = ['temperature', 'vibration', 'pressure']
outlier_stats = {}

for sensor in sensors:
    outliers, lower, upper = detect_outliers_iqr(df_cleaned, sensor)
    n_outliers = outliers.sum()
    outlier_stats[sensor] = {
        'count': n_outliers,
        'percentage': (n_outliers / len(df_cleaned)) * 100,
        'lower_bound': lower,
        'upper_bound': upper
    }
    
    # Cap outliers at bounds instead of removing them
    df_cleaned.loc[df_cleaned[sensor] < lower, sensor] = lower
    df_cleaned.loc[df_cleaned[sensor] > upper, sensor] = upper
    
    print(f"\n{sensor.upper()}:")
    print(f"  Outliers detected: {n_outliers} ({outlier_stats[sensor]['percentage']:.2f}%)")
    print(f"  Bounds: [{lower:.2f}, {upper:.2f}]")
    print(f"   Outliers capped at bounds")

# STEP 4: Data Validation
print("\n" + "=" * 60)
print("STEP 4: DATA VALIDATION")
print("=" * 60)

# Check for negative values in sensors that shouldn't have them
validation_checks = {
    'temperature': (df_cleaned['temperature'] >= 0).all(),
    'vibration': (df_cleaned['vibration'] >= 0).all(),
    'pressure': (df_cleaned['pressure'] >= 0).all(),
    'timestamp_sorted': df_cleaned['timestamp'].is_monotonic_increasing,
    'no_missing': df_cleaned.isnull().sum().sum() == 0
}

print("Validation Results:")
for check, passed in validation_checks.items():
    status = " PASS" if passed else " FAIL"
    print(f"  {check}: {status}")

# Sort by timestamp to ensure time-series order
df_cleaned = df_cleaned.sort_values('timestamp').reset_index(drop=True)

# Save preprocessed data
df_cleaned.to_csv('preprocessed_sensor_data.csv', index=False)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE!")
print("=" * 60)
print(f" Final dataset shape: {df_cleaned.shape}")
print(f" Saved to: preprocessed_sensor_data.csv")

# Generate visualizations
print("\n Generating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Week 1: Data Preprocessing Analysis', fontsize=16, fontweight='bold')

# Plot 1: Before/After comparison for temperature
axes[0, 0].plot(df['timestamp'][:1000], df['temperature'][:1000], 
                alpha=0.5, label='Raw Data', linewidth=1)
axes[0, 0].plot(df_cleaned['timestamp'][:1000], df_cleaned['temperature'][:1000], 
                alpha=0.8, label='Cleaned Data', linewidth=1.5)
axes[0, 0].set_title('Temperature: Raw vs Cleaned Data')
axes[0, 0].set_xlabel('Timestamp')
axes[0, 0].set_ylabel('Temperature (°C)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Missing values heatmap
missing_before = df.isnull().astype(int)
sns.heatmap(missing_before.T, cbar=True, cmap='YlOrRd', ax=axes[0, 1], 
            yticklabels=df.columns)
axes[0, 1].set_title('Missing Values Pattern (Before)')
axes[0, 1].set_xlabel('Data Points')

# Plot 3: Outlier detection - Vibration
axes[1, 0].boxplot([df['vibration'].dropna(), df_cleaned['vibration']], 
                    labels=['Before', 'After'])
axes[1, 0].set_title('Vibration: Outlier Removal')
axes[1, 0].set_ylabel('Vibration (mm/s)')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Summary statistics comparison
summary_stats = pd.DataFrame({
    'Raw Mean': df[sensors].mean(),
    'Cleaned Mean': df_cleaned[sensors].mean(),
    'Raw Std': df[sensors].std(),
    'Cleaned Std': df_cleaned[sensors].std()
})
summary_stats.plot(kind='bar', ax=axes[1, 1])
axes[1, 1].set_title('Statistical Summary: Before vs After')
axes[1, 1].set_xlabel('Sensors')
axes[1, 1].set_ylabel('Value')
axes[1, 1].legend(loc='best')
axes[1, 1].grid(True, alpha=0.3)
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('week1_preprocessing_analysis.png', dpi=300, bbox_inches='tight')
print(" Saved visualization: week1_preprocessing_analysis.png")

print("\n" + "=" * 60)
print(" CLEANED DATA SUMMARY:")
print("=" * 60)
print(df_cleaned.describe())
