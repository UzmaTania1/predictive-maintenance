"""
SparkScale Churn - Telecom Data Generator
=========================================
Generates realistic telecom user log data for churn prediction.
Simulates: call duration, data usage, complaints, billing data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

print("=" * 70)
print("SPARKSCALE CHURN - TELECOM DATA GENERATOR")
print("=" * 70)

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
NUM_USERS = 10000  # Total users
DAYS_OF_DATA = 90  # 3 months of historical data
RECORDS_PER_USER_PER_DAY = 5  # Average daily interactions

print(f"\n📊 Generating data for {NUM_USERS:,} users over {DAYS_OF_DATA} days...")

# Generate user profiles
user_ids = [f"USER_{i:06d}" for i in range(1, NUM_USERS + 1)]

# Assign user segments (High Value, Medium Value, Low Value)
user_segments = np.random.choice(
    ['HIGH_VALUE', 'MEDIUM_VALUE', 'LOW_VALUE'], 
    size=NUM_USERS, 
    p=[0.2, 0.5, 0.3]  # 20% high value, 50% medium, 30% low
)

# Base monthly revenue by segment
segment_revenue = {
    'HIGH_VALUE': 150,
    'MEDIUM_VALUE': 75,
    'LOW_VALUE': 30
}

# Churn probability by segment (high-value users have lower base churn)
segment_churn_base = {
    'HIGH_VALUE': 0.05,
    'MEDIUM_VALUE': 0.10,
    'LOW_VALUE': 0.20
}

# Create user profile DataFrame
users_df = pd.DataFrame({
    'user_id': user_ids,
    'segment': user_segments,
    'tenure_months': np.random.randint(1, 60, NUM_USERS),
    'contract_type': np.random.choice(['MONTHLY', 'ANNUAL', 'TWO_YEAR'], NUM_USERS, p=[0.5, 0.3, 0.2]),
    'has_internet': np.random.choice([0, 1], NUM_USERS, p=[0.1, 0.9]),
    'has_phone': np.random.choice([0, 1], NUM_USERS, p=[0.2, 0.8]),
    'has_streaming': np.random.choice([0, 1], NUM_USERS, p=[0.4, 0.6]),
})

# Generate churn labels with realistic patterns
def calculate_churn_probability(row):
    """Calculate churn probability based on user characteristics"""
    base_prob = segment_churn_base[row['segment']]
    
    # Tenure effect (new users more likely to churn)
    if row['tenure_months'] < 6:
        base_prob *= 2.0
    elif row['tenure_months'] > 24:
        base_prob *= 0.5
    
    # Contract effect (monthly contracts churn more)
    if row['contract_type'] == 'MONTHLY':
        base_prob *= 1.5
    elif row['contract_type'] == 'TWO_YEAR':
        base_prob *= 0.3
    
    return min(base_prob, 0.5)  # Cap at 50%

users_df['churn_probability'] = users_df.apply(calculate_churn_probability, axis=1)
users_df['churned'] = np.random.random(NUM_USERS) < users_df['churn_probability']
users_df['churned'] = users_df['churned'].astype(int)

print(f"✅ Created {NUM_USERS:,} user profiles")
print(f"   Churn rate: {users_df['churned'].mean()*100:.2f}%")

# Generate daily usage logs
print(f"\n📞 Generating daily usage logs...")

start_date = datetime(2024, 1, 1)
all_logs = []

for day_offset in range(DAYS_OF_DATA):
    current_date = start_date + timedelta(days=day_offset)
    
    for idx, user_row in users_df.iterrows():
        user_id = user_row['user_id']
        segment = user_row['segment']
        will_churn = user_row['churned']
        
        # Base usage by segment
        if segment == 'HIGH_VALUE':
            base_calls = 8
            base_duration = 15
            base_data_gb = 5.0
        elif segment == 'MEDIUM_VALUE':
            base_calls = 5
            base_duration = 10
            base_data_gb = 2.5
        else:
            base_calls = 2
            base_duration = 5
            base_data_gb = 1.0
        
        # Churning users show declining usage in last 30 days
        days_to_end = DAYS_OF_DATA - day_offset
        if will_churn and days_to_end <= 30:
            decline_factor = days_to_end / 30
            base_calls = int(base_calls * decline_factor)
            base_duration = base_duration * decline_factor
            base_data_gb = base_data_gb * decline_factor
        
        # Add noise
        num_calls = max(0, int(base_calls + np.random.normal(0, 2)))
        call_duration_mins = max(0, base_duration + np.random.normal(0, 5))
        data_usage_gb = max(0, base_data_gb + np.random.normal(0, 1))
        
        # Generate complaints (churning users complain more)
        complaint_prob = 0.02 if not will_churn else (0.15 if days_to_end <= 30 else 0.05)
        has_complaint = 1 if np.random.random() < complaint_prob else 0
        
        complaint_types = ['BILLING', 'SERVICE', 'NETWORK', 'SUPPORT', None]
        complaint_type = np.random.choice(complaint_types[:4]) if has_complaint else None
        
        # Generate billing data
        monthly_charge = segment_revenue[segment] * (1 + np.random.normal(0, 0.1))
        
        # Late payments (more common for churning users)
        late_payment_prob = 0.05 if not will_churn else 0.25
        late_payment = 1 if np.random.random() < late_payment_prob else 0
        
        all_logs.append({
            'user_id': user_id,
            'date': current_date.strftime('%Y-%m-%d'),
            'num_calls': num_calls,
            'total_call_duration_mins': round(call_duration_mins, 2),
            'data_usage_gb': round(data_usage_gb, 3),
            'sms_count': max(0, int(np.random.normal(10, 5))),
            'has_complaint': has_complaint,
            'complaint_type': complaint_type,
            'monthly_charge': round(monthly_charge, 2),
            'late_payment': late_payment,
            'customer_service_calls': max(0, int(np.random.exponential(0.5))) if has_complaint else 0
        })
    
    if (day_offset + 1) % 10 == 0:
        print(f"   Day {day_offset + 1}/{DAYS_OF_DATA} processed...")

# Create logs DataFrame
logs_df = pd.DataFrame(all_logs)

print(f"\n✅ Generated {len(logs_df):,} daily usage records")

# Save datasets
os.makedirs('data', exist_ok=True)

# Save as CSV (for smaller datasets)
users_df.to_csv('data/users.csv', index=False)
logs_df.to_csv('data/usage_logs.csv', index=False)

# Save as Parquet (for Spark - more efficient)
users_df.to_parquet('data/users.parquet', index=False)
logs_df.to_parquet('data/usage_logs.parquet', index=False)

print("\n" + "=" * 70)
print("DATA GENERATION COMPLETE!")
print("=" * 70)
print(f"\n📁 Files saved:")
print(f"   • data/users.csv ({os.path.getsize('data/users.csv')/1024:.1f} KB)")
print(f"   • data/usage_logs.csv ({os.path.getsize('data/usage_logs.csv')/1024/1024:.1f} MB)")
print(f"   • data/users.parquet ({os.path.getsize('data/users.parquet')/1024:.1f} KB)")
print(f"   • data/usage_logs.parquet ({os.path.getsize('data/usage_logs.parquet')/1024/1024:.1f} MB)")

print(f"\n📊 Dataset Summary:")
print(f"   Users: {NUM_USERS:,}")
print(f"   Days: {DAYS_OF_DATA}")
print(f"   Total records: {len(logs_df):,}")
print(f"   Churn rate: {users_df['churned'].mean()*100:.2f}%")

print(f"\n📋 User Segments:")
print(users_df['segment'].value_counts())

print(f"\n📋 Churn by Segment:")
print(users_df.groupby('segment')['churned'].mean().round(3))


