# Databricks Feature Engineering — Local Python Client

A complete Python project to connect from your local PC to Databricks and run
feature engineering pipelines using the Databricks Feature Store and Batch Config.

## Project Structure

```
databricks_feature_eng/
├── README.md
├── requirements.txt
├── .env.example
├── config/
│   └── databricks_config.py       # Connection & cluster config
├── feature_store/
│   ├── __init__.py
│   ├── feature_table_manager.py   # Create/manage feature tables
│   ├── feature_writer.py          # Write features to store
│   └── feature_reader.py          # Read features for training/serving
├── pipelines/
│   ├── __init__.py
│   ├── batch_pipeline.py          # BatchConfig-based feature pipeline
│   └── streaming_pipeline.py      # Streaming feature pipeline
├── transformations/
│   ├── __init__.py
│   └── feature_transforms.py      # Reusable PySpark transformations
├── jobs/
│   ├── __init__.py
│   └── job_submitter.py           # Submit jobs to Databricks via REST API
├── utils/
│   ├── __init__.py
│   ├── spark_session.py           # Remote Spark session via Databricks Connect
│   └── logger.py
└── main.py                        # Entry point — runs the full pipeline
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure credentials
```bash
cp .env.example .env
# Edit .env with your Databricks workspace URL and token
```

### 3. Configure Databricks CLI (optional but recommended)
```bash
databricks configure --token
```

### 4. Run the pipeline
```bash
python main.py
```

## Key Concepts

| Concept | Description |
|---|---|
| `FeatureStoreClient` | Databricks SDK client for the Feature Store |
| `BatchConfig` | Defines how features are computed in batch mode |
| `FeatureTable` | Registered table in the Databricks Feature Store |
| `FeatureLookup` | Joins features at training/inference time |
| `Databricks Connect` | Runs PySpark code locally against a remote Databricks cluster |
