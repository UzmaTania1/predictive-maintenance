"""
SparkScale Churn - Week 2: Spark SQL Feature Engineering
=========================================================
Production-grade feature engineering using PySpark for scalable 
user churn prediction on telecom data.

Key Components:
1. Spark SQL for complex aggregations (90-day rolling windows, user-level stats)
2. VectorAssembler for ML pipeline feature combination
3. DAG Execution Plan analysis and optimization
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, 
    DoubleType, DateType, TimestampType
)
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml import Pipeline
import time
import json
import os

# ============================================================================
# SECTION 1: SPARK SESSION INITIALIZATION
# ============================================================================
print("=" * 70)
print("SPARKSCALE CHURN - WEEK 2: SPARK SQL FEATURE ENGINEERING")
print("=" * 70)

# Create Spark Session with optimized configuration
spark = SparkSession.builder \
    .appName("SparkScaleChurn_FeatureEngineering") \
    .master("local[*]") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .config("spark.ui.enabled", "true") \
    .config("spark.ui.port", "4040") \
    .getOrCreate()

# Set log level
spark.sparkContext.setLogLevel("WARN")

print(f"\n✅ Spark Session created: {spark.version}")
print(f"   App Name: {spark.sparkContext.appName}")
print(f"   Master: {spark.sparkContext.master}")
print(f"   Spark UI: http://localhost:4040")

# ============================================================================
# SECTION 2: DATA LOADING WITH SCHEMA VALIDATION
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 2: DATA LOADING WITH SCHEMA VALIDATION")
print("=" * 70)

# Define explicit schemas for data validation
users_schema = StructType([
    StructField("user_id", StringType(), False),
    StructField("segment", StringType(), True),
    StructField("tenure_months", IntegerType(), True),
    StructField("contract_type", StringType(), True),
    StructField("has_internet", IntegerType(), True),
    StructField("has_phone", IntegerType(), True),
    StructField("has_streaming", IntegerType(), True),
    StructField("churn_probability", DoubleType(), True),
    StructField("churned", IntegerType(), False)
])

logs_schema = StructType([
    StructField("user_id", StringType(), False),
    StructField("date", StringType(), True),
    StructField("num_calls", IntegerType(), True),
    StructField("total_call_duration_mins", DoubleType(), True),
    StructField("data_usage_gb", DoubleType(), True),
    StructField("sms_count", IntegerType(), True),
    StructField("has_complaint", IntegerType(), True),
    StructField("complaint_type", StringType(), True),
    StructField("monthly_charge", DoubleType(), True),
    StructField("late_payment", IntegerType(), True),
    StructField("customer_service_calls", IntegerType(), True)
])

# Load data with schema enforcement
start_time = time.time()

# Try Parquet first (more efficient), fallback to CSV
try:
    users_df = spark.read.parquet("data/users.parquet")
    logs_df = spark.read.parquet("data/usage_logs.parquet")
    print("📂 Loaded data from Parquet format (optimized)")
except:
    users_df = spark.read.csv("data/users.csv", header=True, schema=users_schema)
    logs_df = spark.read.csv("data/usage_logs.csv", header=True, schema=logs_schema)
    print("📂 Loaded data from CSV format")

# Convert date string to DateType
logs_df = logs_df.withColumn("date", F.to_date(F.col("date"), "yyyy-MM-dd"))

load_time = time.time() - start_time

print(f"\n✅ Data loaded in {load_time:.2f} seconds")
print(f"   Users: {users_df.count():,} rows")
print(f"   Usage Logs: {logs_df.count():,} rows")

# Schema validation
print("\n📋 Users Schema:")
users_df.printSchema()

print("📋 Usage Logs Schema:")
logs_df.printSchema()

# Cache for repeated operations
users_df.cache()
logs_df.cache()
print("✅ DataFrames cached for optimized processing")

# ============================================================================
# SECTION 3: SPARK SQL FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 3: SPARK SQL FEATURE ENGINEERING")
print("=" * 70)

# Register DataFrames as SQL temporary views
users_df.createOrReplaceTempView("users")
logs_df.createOrReplaceTempView("usage_logs")

print("✅ Registered temporary SQL views: 'users', 'usage_logs'")

# ----------------------------------------------------------------------------
# 3.1 USER-LEVEL AGGREGATIONS (Last 90 Days)
# ----------------------------------------------------------------------------
print("\n📊 Creating User-Level Aggregate Features (Last 90 Days)...")

start_time = time.time()

user_agg_query = """
SELECT 
    user_id,
    
    -- Call Statistics (Last 90 Days)
    SUM(num_calls) as total_calls_90d,
    AVG(num_calls) as avg_daily_calls_90d,
    MAX(num_calls) as max_daily_calls_90d,
    STDDEV(num_calls) as std_daily_calls_90d,
    
    -- Call Duration Statistics
    SUM(total_call_duration_mins) as total_call_duration_90d,
    AVG(total_call_duration_mins) as avg_call_duration_90d,
    MAX(total_call_duration_mins) as max_call_duration_90d,
    
    -- Data Usage Statistics
    SUM(data_usage_gb) as total_data_usage_90d,
    AVG(data_usage_gb) as avg_daily_data_90d,
    MAX(data_usage_gb) as max_daily_data_90d,
    STDDEV(data_usage_gb) as std_daily_data_90d,
    
    -- SMS Statistics
    SUM(sms_count) as total_sms_90d,
    AVG(sms_count) as avg_daily_sms_90d,
    
    -- Complaint Metrics
    SUM(has_complaint) as total_complaints_90d,
    SUM(customer_service_calls) as total_service_calls_90d,
    
    -- Billing Metrics
    AVG(monthly_charge) as avg_monthly_charge_90d,
    SUM(late_payment) as total_late_payments_90d,
    
    -- Activity Metrics
    COUNT(DISTINCT date) as active_days_90d,
    DATEDIFF(MAX(date), MIN(date)) as span_days
    
FROM usage_logs
GROUP BY user_id
"""

user_aggregates = spark.sql(user_agg_query)
print(f"✅ User-level aggregates computed in {time.time() - start_time:.2f}s")

# ----------------------------------------------------------------------------
# 3.2 TIME-WINDOWED FEATURES (30/60/90 Day Windows)
# ----------------------------------------------------------------------------
print("\n📊 Creating Time-Windowed Features (30/60/90 Day Comparisons)...")

start_time = time.time()

# Get the max date in the dataset
max_date = logs_df.agg(F.max("date")).collect()[0][0]

time_window_query = f"""
SELECT 
    user_id,
    
    -- Last 30 Days
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 30) THEN data_usage_gb ELSE 0 END) as data_usage_30d,
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 30) THEN num_calls ELSE 0 END) as calls_30d,
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 30) THEN has_complaint ELSE 0 END) as complaints_30d,
    
    -- Last 60 Days
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 60) THEN data_usage_gb ELSE 0 END) as data_usage_60d,
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 60) THEN num_calls ELSE 0 END) as calls_60d,
    SUM(CASE WHEN date >= DATE_SUB('{max_date}', 60) THEN has_complaint ELSE 0 END) as complaints_60d,
    
    -- Last 90 Days (Full Period)
    SUM(data_usage_gb) as data_usage_90d_full,
    SUM(num_calls) as calls_90d_full,
    SUM(has_complaint) as complaints_90d_full
    
FROM usage_logs
GROUP BY user_id
"""

time_window_features = spark.sql(time_window_query)

# Calculate trend features (decline ratios)
time_window_features = time_window_features.withColumn(
    "data_usage_trend",
    F.when(F.col("data_usage_60d") > 0, 
           F.col("data_usage_30d") / (F.col("data_usage_60d") - F.col("data_usage_30d") + 1))
    .otherwise(0)
).withColumn(
    "calls_trend",
    F.when(F.col("calls_60d") > 0,
           F.col("calls_30d") / (F.col("calls_60d") - F.col("calls_30d") + 1))
    .otherwise(0)
).withColumn(
    "complaint_acceleration",
    F.col("complaints_30d") - (F.col("complaints_60d") - F.col("complaints_30d"))
)

print(f"✅ Time-windowed features computed in {time.time() - start_time:.2f}s")

# ----------------------------------------------------------------------------
# 3.3 BEHAVIORAL PATTERN FEATURES
# ----------------------------------------------------------------------------
print("\n📊 Creating Behavioral Pattern Features...")

start_time = time.time()

# Day of week patterns
dow_pattern_query = """
SELECT 
    user_id,
    
    -- Weekend vs Weekday usage
    AVG(CASE WHEN DAYOFWEEK(date) IN (1, 7) THEN data_usage_gb ELSE NULL END) as avg_weekend_data,
    AVG(CASE WHEN DAYOFWEEK(date) NOT IN (1, 7) THEN data_usage_gb ELSE NULL END) as avg_weekday_data,
    
    AVG(CASE WHEN DAYOFWEEK(date) IN (1, 7) THEN num_calls ELSE NULL END) as avg_weekend_calls,
    AVG(CASE WHEN DAYOFWEEK(date) NOT IN (1, 7) THEN num_calls ELSE NULL END) as avg_weekday_calls,
    
    -- Most active day
    MODE(DAYOFWEEK(date)) as most_active_day

FROM usage_logs
GROUP BY user_id
"""

behavioral_features = spark.sql(dow_pattern_query)

# Calculate weekend/weekday ratios
behavioral_features = behavioral_features.withColumn(
    "weekend_weekday_data_ratio",
    F.when(F.col("avg_weekday_data") > 0,
           F.col("avg_weekend_data") / F.col("avg_weekday_data"))
    .otherwise(0)
).withColumn(
    "weekend_weekday_calls_ratio",
    F.when(F.col("avg_weekday_calls") > 0,
           F.col("avg_weekend_calls") / F.col("avg_weekday_calls"))
    .otherwise(0)
)

print(f"✅ Behavioral pattern features computed in {time.time() - start_time:.2f}s")

# ----------------------------------------------------------------------------
# 3.4 JOIN ALL FEATURES
# ----------------------------------------------------------------------------
print("\n📊 Joining All Feature Sets...")

start_time = time.time()

# Join all feature DataFrames
features_df = users_df.alias("u") \
    .join(user_aggregates.alias("agg"), "user_id", "left") \
    .join(time_window_features.alias("tw"), "user_id", "left") \
    .join(behavioral_features.alias("beh"), "user_id", "left")

# Fill nulls with 0 for numeric columns
numeric_cols = [col for col, dtype in features_df.dtypes 
                if dtype in ('int', 'bigint', 'double', 'float')]
features_df = features_df.fillna(0, subset=numeric_cols)

print(f"✅ Features joined in {time.time() - start_time:.2f}s")
print(f"   Total features: {len(features_df.columns)}")

# ============================================================================
# SECTION 4: VECTOR ASSEMBLER FOR ML PIPELINE
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 4: VECTOR ASSEMBLER FOR ML PIPELINE")
print("=" * 70)

# Define feature columns for the ML model
feature_columns = [
    # User profile features
    'tenure_months', 'has_internet', 'has_phone', 'has_streaming',
    
    # Usage aggregates
    'total_calls_90d', 'avg_daily_calls_90d', 'max_daily_calls_90d', 'std_daily_calls_90d',
    'total_call_duration_90d', 'avg_call_duration_90d', 'max_call_duration_90d',
    'total_data_usage_90d', 'avg_daily_data_90d', 'max_daily_data_90d', 'std_daily_data_90d',
    'total_sms_90d', 'avg_daily_sms_90d',
    
    # Complaint & service metrics
    'total_complaints_90d', 'total_service_calls_90d',
    
    # Billing metrics
    'avg_monthly_charge_90d', 'total_late_payments_90d',
    
    # Activity metrics
    'active_days_90d',
    
    # Time-windowed features
    'data_usage_30d', 'calls_30d', 'complaints_30d',
    'data_usage_trend', 'calls_trend', 'complaint_acceleration',
    
    # Behavioral patterns
    'weekend_weekday_data_ratio', 'weekend_weekday_calls_ratio'
]

# Check which columns exist
existing_feature_cols = [c for c in feature_columns if c in features_df.columns]
print(f"\n📋 Feature columns for ML model: {len(existing_feature_cols)}")

# String indexer for categorical features
segment_indexer = StringIndexer(inputCol="segment", outputCol="segment_indexed", handleInvalid="keep")
contract_indexer = StringIndexer(inputCol="contract_type", outputCol="contract_type_indexed", handleInvalid="keep")

# Add indexed columns to feature list
indexed_features = existing_feature_cols + ['segment_indexed', 'contract_type_indexed']

# Create VectorAssembler
print("\n🔧 Creating VectorAssembler...")
assembler = VectorAssembler(
    inputCols=indexed_features,
    outputCol="features_raw",
    handleInvalid="skip"
)

# Create StandardScaler for feature normalization
scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withStd=True,
    withMean=True
)

# Build the feature pipeline
feature_pipeline = Pipeline(stages=[
    segment_indexer,
    contract_indexer,
    assembler,
    scaler
])

print("✅ Feature Pipeline created with stages:")
print("   1. StringIndexer (segment)")
print("   2. StringIndexer (contract_type)")
print("   3. VectorAssembler")
print("   4. StandardScaler")

# Fit and transform
print("\n🔄 Fitting and transforming features...")
start_time = time.time()

pipeline_model = feature_pipeline.fit(features_df)
final_features_df = pipeline_model.transform(features_df)

print(f"✅ Pipeline transformation completed in {time.time() - start_time:.2f}s")

# Show sample of final features
print("\n📋 Sample of Final Feature Vectors:")
final_features_df.select("user_id", "segment", "churned", "features").show(5, truncate=False)

# ============================================================================
# SECTION 5: DAG EXECUTION PLAN ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 5: DAG EXECUTION PLAN ANALYSIS")
print("=" * 70)

print("\n📊 Analyzing Spark Execution Plans...")

# 5.1 Explain Plan for User Aggregations
print("\n" + "-" * 50)
print("5.1 EXECUTION PLAN: User Aggregations Query")
print("-" * 50)
user_aggregates.explain(mode="formatted")

# 5.2 Explain Plan for Time Window Features
print("\n" + "-" * 50)
print("5.2 EXECUTION PLAN: Time Window Features")
print("-" * 50)
time_window_features.explain(mode="formatted")

# 5.3 Explain Plan for Final Join
print("\n" + "-" * 50)
print("5.3 EXECUTION PLAN: Final Feature Join")
print("-" * 50)
features_df.explain(mode="formatted")

# 5.4 Physical Plan Analysis
print("\n" + "-" * 50)
print("5.4 PHYSICAL PLAN: Final Features DataFrame")
print("-" * 50)
final_features_df.explain(mode="extended")

# ============================================================================
# SECTION 6: EXECUTION METRICS & BOTTLENECK ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 6: EXECUTION METRICS & BOTTLENECK ANALYSIS")
print("=" * 70)

# Force evaluation and collect metrics
print("\n🔍 Triggering execution and collecting metrics...")

start_time = time.time()
row_count = final_features_df.count()
execution_time = time.time() - start_time

print(f"\n📊 Execution Summary:")
print(f"   Total rows processed: {row_count:,}")
print(f"   Total execution time: {execution_time:.2f} seconds")
print(f"   Rows per second: {row_count/execution_time:,.0f}")

# Get partition info
num_partitions = final_features_df.rdd.getNumPartitions()
print(f"\n📊 Partition Analysis:")
print(f"   Number of partitions: {num_partitions}")
print(f"   Estimated rows per partition: {row_count // num_partitions:,}")

# Identify potential bottlenecks
print("\n⚠️  POTENTIAL BOTTLENECKS IDENTIFIED:")
print("-" * 50)

bottlenecks = []

# Check for data skew
partition_sizes = final_features_df.rdd.mapPartitions(lambda x: [sum(1 for _ in x)]).collect()
if partition_sizes:
    max_size = max(partition_sizes)
    min_size = min(partition_sizes)
    avg_size = sum(partition_sizes) / len(partition_sizes)
    skew_ratio = max_size / (avg_size + 1)
    
    if skew_ratio > 2:
        bottlenecks.append(f"DATA SKEW: Max partition ({max_size}) is {skew_ratio:.1f}x larger than average ({avg_size:.0f})")
        print(f"   ❌ Data Skew Detected: Partition imbalance ratio = {skew_ratio:.1f}x")
    else:
        print(f"   ✅ Partition Balance: Good (skew ratio = {skew_ratio:.1f}x)")

# Check shuffle operations
print("\n📊 Shuffle Operations Analysis:")
print("   - GROUP BY operations trigger shuffles")
print("   - JOIN operations trigger shuffles")
print("   - Recommendation: Use broadcast joins for small tables")

# Optimization recommendations
print("\n💡 OPTIMIZATION RECOMMENDATIONS:")
print("-" * 50)
print("""
1. PARTITIONING STRATEGY:
   - Partition logs by user_id for faster joins
   - Use: logs_df.repartition('user_id')
   
2. BROADCAST JOIN:
   - Users table is small (~10K rows)
   - Use: from pyspark.sql.functions import broadcast
   - spark.sql("SELECT /*+ BROADCAST(users) */ ...")
   
3. CACHING:
   - Cache intermediate results that are reused
   - Current caching: users_df, logs_df ✅
   
4. PREDICATE PUSHDOWN:
   - Filter data early in the pipeline
   - Use partitioned Parquet files
   
5. COLUMNAR STORAGE:
   - Using Parquet format ✅
   - Enables column pruning optimization
""")

# ============================================================================
# SECTION 7: SAVE RESULTS
# ============================================================================
print("\n" + "=" * 70)
print("SECTION 7: SAVING ENGINEERED FEATURES")
print("=" * 70)

# Select relevant columns for output
output_columns = ['user_id', 'segment', 'contract_type', 'churned'] + existing_feature_cols

# Save to Parquet
output_path = "data/features_engineered"
final_features_df.select(output_columns + ['features']) \
    .write.mode("overwrite") \
    .parquet(output_path)

print(f"✅ Saved engineered features to: {output_path}")

# Save feature metadata
feature_metadata = {
    "feature_columns": existing_feature_cols,
    "total_features": len(existing_feature_cols),
    "total_records": row_count,
    "pipeline_stages": ["StringIndexer_segment", "StringIndexer_contract", "VectorAssembler", "StandardScaler"]
}

with open("data/feature_metadata.json", "w") as f:
    json.dump(feature_metadata, f, indent=2)

print("✅ Saved feature metadata to: data/feature_metadata.json")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("WEEK 2 FEATURE ENGINEERING COMPLETE!")
print("=" * 70)

print(f"""
📊 SUMMARY:
   
   Data Processing:
   - Users processed: {users_df.count():,}
   - Usage log records: {logs_df.count():,}
   
   Feature Engineering:
   - Total features created: {len(existing_feature_cols)}
   - Feature categories:
     • User profile features: 4
     • Usage aggregates: 14
     • Complaint metrics: 2
     • Billing metrics: 2
     • Time-windowed features: 6
     • Behavioral patterns: 2
   
   ML Pipeline:
   - VectorAssembler: Combines {len(indexed_features)} features
   - StandardScaler: Normalizes feature vectors
   
   DAG Analysis:
   - Execution plans analyzed ✅
   - Bottlenecks identified ✅
   - Optimization recommendations provided ✅
   
   Output Files:
   - data/features_engineered/ (Parquet)
   - data/feature_metadata.json

🌐 View Spark UI at: http://localhost:4040
""")

# Keep Spark UI running for DAG visualization
print("\n⏳ Keeping Spark session active for UI inspection...")
print("   Press Ctrl+C to stop and exit")

try:
    input("\nPress Enter to stop Spark session...")
except:
    pass

# Stop Spark session
spark.stop()
print("\n✅ Spark session stopped")


