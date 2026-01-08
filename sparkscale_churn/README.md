# SparkScale Churn - Big Data Churn Prediction

## Week 2: Spark SQL Feature Engineering & DAG Analysis

### Project Overview
Production-grade feature engineering pipeline using **Apache Spark (PySpark)** for scalable user churn prediction on telecom data.

### Key Components

#### 1. Spark SQL for Complex Aggregations
- **90-Day Rolling Windows**: User-level statistics across 3 months
- **Multi-Window Features**: 30/60/90 day comparisons for trend detection
- **Behavioral Patterns**: Weekend vs weekday usage analysis

#### 2. VectorAssembler ML Pipeline
- StringIndexer for categorical features
- VectorAssembler for feature combination (32 dimensions)
- StandardScaler for normalization

#### 3. DAG Execution Plan Analysis
- Physical and logical plan inspection
- Shuffle operation identification
- Bottleneck detection and optimization recommendations

---

## Project Structure

```
sparkscale_churn/
├── data/                              # Generated data files
│   ├── users.parquet                  # User profiles
│   ├── usage_logs.parquet             # Daily usage logs
│   └── features_engineered/           # Output feature vectors
├── output/                            # Analysis outputs
│   ├── week2_dag_analysis.png         # DAG visualization
│   ├── week2_feature_engineering_summary.png
│   └── week2_analysis_report.txt
├── generate_telecom_data.py           # Data generator script
├── week2_spark_feature_engineering.py # Main feature engineering
├── week2_dag_analysis.py              # DAG visualization
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data
```bash
python generate_telecom_data.py
```

### 3. Run Feature Engineering
```bash
python week2_spark_feature_engineering.py
```

### 4. Generate Visualizations
```bash
python week2_dag_analysis.py
```

---

## Spark SQL Features Created

### User-Level Aggregates (90 Days)
| Feature | Description | SQL Function |
|---------|-------------|--------------|
| `total_calls_90d` | Total calls in 90 days | SUM |
| `avg_daily_calls_90d` | Average daily calls | AVG |
| `std_daily_calls_90d` | Call count variation | STDDEV |
| `total_data_usage_90d` | Total GB used | SUM |
| `avg_monthly_charge_90d` | Average billing | AVG |
| `total_complaints_90d` | Complaint count | SUM |

### Time-Windowed Features
| Feature | Description |
|---------|-------------|
| `data_usage_30d` | Data usage in last 30 days |
| `data_usage_trend` | Usage change ratio |
| `complaint_acceleration` | Complaint rate change |

### Behavioral Patterns
| Feature | Description |
|---------|-------------|
| `weekend_weekday_data_ratio` | Weekend/weekday usage ratio |
| `most_active_day` | Day with highest activity |

---

## DAG Execution Plan Analysis

### Identified Bottlenecks

1. **Shuffle Operations (High Impact)**
   - 3 GROUP BY operations trigger data shuffles
   - ~60% of total execution time

2. **Data Skew (Medium Impact)**
   - Uneven partition distribution
   - High-activity users cause imbalance

### Optimization Recommendations

```python
# 1. Broadcast Join for small tables
from pyspark.sql.functions import broadcast
features_df = logs_df.join(broadcast(users_df), "user_id")

# 2. Pre-partition by join key
logs_df = logs_df.repartition(200, "user_id")

# 3. Enable adaptive execution
spark.conf.set("spark.sql.adaptive.enabled", "true")
```

---

## VectorAssembler Pipeline

```
Raw Features (30 cols)
        ↓
StringIndexer (segment → index)
        ↓
StringIndexer (contract_type → index)
        ↓
VectorAssembler (→ 32-dim vector)
        ↓
StandardScaler (normalize)
        ↓
ML-Ready Feature Vector
```

---

## Viewing Spark UI

When running `week2_spark_feature_engineering.py`, access the Spark UI at:
```
http://localhost:4040
```

This shows:
- **Jobs**: Overall execution progress
- **Stages**: Individual stage breakdown
- **Storage**: Cached DataFrames
- **SQL**: Query execution plans
- **DAG Visualization**: Interactive stage graph

---

## Production Deployment (2TB Scale)

For processing 2TB telecom data:

| Component | Recommendation |
|-----------|----------------|
| Cluster | 10+ worker nodes |
| Memory | 32GB per node |
| Cores | 8 cores per node |
| Storage | Parquet with Snappy |
| Partitioning | By date + user_id |

Estimated processing:
- Initial load: 2-4 hours
- Daily incremental: 15-30 minutes

---

## Next Steps (Week 3+)

1. Train ML models (Random Forest, GBT)
2. Implement model evaluation
3. Set up MLflow for tracking
4. Deploy prediction service


