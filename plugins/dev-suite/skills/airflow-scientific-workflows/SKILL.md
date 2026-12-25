---
name: airflow-scientific-workflows
disable-model-invocation: true
description: Design Apache Airflow DAGs for scientific data pipelines, batch computations, distributed simulations, and time-series data ingestion with PostgreSQL/TimescaleDB integration. Use when orchestrating experimental workflows or coordinating scientific computations.
---

# Airflow Scientific Workflows

## Expert Agent

For scientific pipeline orchestration, DAG design, and batch computation workflows, delegate to:

- **`automation-engineer`**: Designs efficient pipeline architectures with scheduling, parallelization, and orchestration.
  - *Location*: `../../agents/automation-engineer.md`

Apache Airflow patterns for scientific data pipelines and computation orchestration.

---

## Pattern Selection

| Pattern | Use Case | Airflow Features |
|---------|----------|------------------|
| ETL Pipeline | Experimental data processing | PythonOperator, SQLExecuteQueryOperator |
| Distributed Compute | Parallel simulations | TaskGroup, dynamic tasks |
| Time-Series | Sensor data ingestion | TimescaleDB, continuous aggregates |
| Array Processing | Multi-dimensional data | PostgreSQL bytea, JAX |
| Data Quality | Validation gates | BranchPythonOperator, Sensors |
| Batch ML | Model training | TaskGroup, KubernetesPodOperator |

---

## Time-Series Pipeline

```python
import pandas as pd
from airflow.sdk import DAG
from airflow.providers.standard.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from datetime import datetime, timedelta

default_args = {
    'owner': 'scientific-team',
    'retries': 3,
    'retry_delay': timedelta(minutes=5),
}

with DAG('timeseries_pipeline', default_args=default_args,
         schedule=timedelta(hours=6), start_date=datetime(2025, 1, 1),
         catchup=False) as dag:

    def extract(**context):
        path = f"/data/staging/{context['run_id']}_raw.parquet"
        pd.read_csv('/data/experiments/latest.csv').to_parquet(path)
        return path  # XCom carries the path; Parquet keeps float64 and timestamps exact

    def process(**context):
        raw = pd.read_parquet(context['ti'].xcom_pull(task_ids='extract'))
        path = f"/data/staging/{context['run_id']}_processed.parquet"
        apply_scientific_processing(raw).to_parquet(path)
        return path

    def store(**context):
        data = pd.read_parquet(context['ti'].xcom_pull(task_ids='process'))
        hook = PostgresHook(postgres_conn_id='scientific_db')
        # Shortcut: append is not idempotent, so a rerun/retry duplicates rows; for production, scope input to the data interval and upsert on (experiment_id, timestamp)
        data.to_sql('timeseries_data', hook.get_sqlalchemy_engine(), if_exists='append', index=False)

    extract_task = PythonOperator(task_id='extract', python_callable=extract)
    process_task = PythonOperator(task_id='process', python_callable=process)
    store_task = PythonOperator(task_id='store', python_callable=store)

    extract_task >> process_task >> store_task
```

---

## Distributed Simulations

```python
from airflow.sdk import TaskGroup

with DAG('distributed_simulations', ...) as dag:
    with TaskGroup('parallel_simulations') as sim_group:
        for sim_id in range(100):
            PythonOperator(
                task_id=f'simulation_{sim_id}',
                python_callable=run_simulation,
                op_kwargs={'simulation_id': sim_id, 'params': get_params(sim_id)}
            )

    aggregate = PythonOperator(
        task_id='aggregate_results',
        python_callable=aggregate_simulation_results
    )

    sim_group >> aggregate
```

---

## Data Quality Validation

```python
from airflow.sdk import task
from airflow.providers.smtp.operators.smtp import EmailOperator
from airflow.providers.standard.operators.python import BranchPythonOperator

@task
def validate_data(data_path):
    data = load_data(data_path)
    checks = {
        'missing_values': check_missing_values(data),
        'outliers': check_outliers(data, n_sigma=5),
        'calibration': check_calibration(data)
    }
    return 'process_data' if all(checks.values()) else 'alert_team'

def branch_on_validation(**context):
    return context['ti'].xcom_pull(task_ids='validate_data')

with DAG('data_quality_pipeline', ...) as dag:
    validate = validate_data('/data/latest')
    branch = BranchPythonOperator(task_id='check', python_callable=branch_on_validation)
    process = PythonOperator(task_id='process_data', python_callable=process_valid_data)
    alert = EmailOperator(task_id='alert_team', to=['team@example.com'],
                          subject='Data Quality Alert', html_content='Validation failed')

    validate >> branch >> [process, alert]
```

---

## TimescaleDB Integration

```sql
-- Enable TimescaleDB for time-series
CREATE EXTENSION IF NOT EXISTS timescaledb;
SELECT create_hypertable('timeseries_data', 'timestamp');

-- Indexes for scientific queries
CREATE INDEX idx_experiment_time ON timeseries_data (experiment_id, timestamp DESC);

-- Performance settings
ALTER SYSTEM SET shared_buffers = '4GB';  -- takes effect after a server restart
ALTER SYSTEM SET work_mem = '256MB';
```

```python
@task
def optimize_scientific_db():
    hook = PostgresHook(postgres_conn_id='scientific_db')
    hook.run("ANALYZE timeseries_data;")
    hook.run("VACUUM ANALYZE;", autocommit=True)  # VACUUM cannot run in a transaction
```

---

## Array Data Storage

```python
from airflow.sdk import task
from airflow.providers.postgres.hooks.postgres import PostgresHook
from sqlalchemy import text
import numpy as np

@task
def process_array_data(run_id=None):  # Airflow passes run_id
    data_3d = np.load('/data/experiment_3d.npy')
    data_3d = data_3d.astype(np.result_type(data_3d, np.float64))  # float64/complex128
    path = f'/data/experiment_3d_magnitude_{run_id}.npy'  # one file per run; /data must be shared by all workers
    np.save(path, np.abs(np.fft.fftn(data_3d)))
    return path

@task
def store_array(path):
    arr = np.load(path)
    engine = PostgresHook(postgres_conn_id='scientific_db').get_sqlalchemy_engine()
    with engine.begin() as conn:  # begin() commits on success
        conn.execute(text("""
            INSERT INTO array_data (experiment_id, data, shape, dtype)
            VALUES (:exp, :data, :shape, :dtype)
        """), {'exp': 'exp_001', 'data': arr.tobytes(), 'shape': list(arr.shape), 'dtype': str(arr.dtype)})
```

---

## Parallelization Strategies

| Strategy | Implementation | Use Case |
|----------|----------------|----------|
| **Task Parallelism** | `TaskGroup` + Dynamic Task Mapping | Independent simulation runs |
| **Data Parallelism** | Sharded datasets processed by workers | Large ETL jobs |
| **Celery Executor** | Scale workers horizontally | High throughput tasks |
| **Kubernetes Executor** | Pod per task | Resource-intensive isolation |

## Best Practices

| Practice | Implementation |
|----------|----------------|
| PostgresHook | Connection pooling, reuse |
| TaskGroups | Parallelize independent tasks |
| bytea for arrays | Store with shape/dtype metadata |
| TimescaleDB | Time-series optimization |
| Data validation | Before processing |
| XCom sparingly | Large data in shared storage |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Large XCom payloads | Use shared storage (S3, NFS) |
| No retry logic | Set retries in default_args |
| Sequential when parallel OK | Use TaskGroup |
| Missing dependencies | Use proper task ordering |
| No data validation | Add BranchPythonOperator gates |

---

## Checklist

- [ ] DAG default_args configured (retries, owner)
- [ ] Task dependencies correctly ordered
- [ ] Data validation gates implemented
- [ ] PostgreSQL connections use hooks
- [ ] Large data stored externally (not XCom)
- [ ] Parallel tasks use TaskGroup

---

**Version**: 1.0.5
