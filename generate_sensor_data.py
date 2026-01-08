import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# Set random seed for reproducibility
np.random.seed(42)

# Generate timestamps for 60 days of data (every 10 minutes)
start_date = datetime(2024, 1, 1)
timestamps = [start_date + timedelta(minutes=10*i) for i in range(8640)]

# Create data for 500 robotic arms (we'll generate sample for 5 arms for demo)
num_arms = 5
data = []

for arm_id in range(1, num_arms + 1):
    for i, ts in enumerate(timestamps):
        # Normal operation parameters
        base_vibration = 0.5 + np.random.normal(0, 0.1)
        base_temperature = 65 + np.random.normal(0, 3)
        base_pressure = 100 + np.random.normal(0, 5)
        
        # Simulate gradual degradation leading to failure
        # Failure occurs at specific times (simulate 3-4 failures per arm)
        failure_points = [2000, 4500, 7000]
        failure = 0
        
        for fp in failure_points:
            if abs(i - fp) < 144:  # 24 hours before failure (144 * 10 min)
                degradation_factor = (144 - abs(i - fp)) / 144
                base_vibration += degradation_factor * 2.0
                base_temperature += degradation_factor * 15
                base_pressure -= degradation_factor * 20
                
                if abs(i - fp) < 1:  # Mark failure point
                    failure = 1
        
        data.append({
            'timestamp': ts,
            'arm_id': f'ARM_{arm_id:03d}',
            'vibration': max(0, base_vibration),
            'temperature': base_temperature,
            'pressure': max(0, base_pressure),
            'failure_24h': failure
        })

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('sensor_data_raw.csv', index=False)
print(f"[OK] Generated dataset with {len(df)} records")
print(f"[OK] Shape: {df.shape}")
print(f"[OK] Columns: {df.columns.tolist()}")
print(f"[OK] Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"[OK] Number of failures: {df['failure_24h'].sum()}")
print("\nFirst few rows:")
print(df.head(10))
print("\nDataset saved as 'sensor_data_raw.csv'")