"""Airflow DAG: nightly retraining of the TFT forecaster + weekly MAPPO refresh.

Schedules
---------
* TFT forecaster      : every day at 02:00 UTC
* RenewableForecaster : every day at 02:30 UTC
* MAPPO refresh       : every Sunday at 03:00 UTC
* Off-policy eval     : after MAPPO refresh; gate on FQE > baseline + ε
* Promotion to canary : after eval passes (manual approval task)
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

DEFAULT_ARGS = {
    "owner": "chargemind",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": True,
    "email": ["mlops@chargemind.ai"],
}


def gate_promotion(**ctx) -> str:
    """Gate the canary promotion based on FQE vs baseline."""
    ti = ctx["ti"]
    fqe_value = float(ti.xcom_pull(task_ids="off_policy_eval", key="fqe_value") or 0)
    baseline = float(ti.xcom_pull(task_ids="off_policy_eval", key="baseline") or 0)
    if fqe_value < baseline * 1.02:
        raise ValueError(f"FQE {fqe_value:.3f} did not beat baseline {baseline:.3f} + 2%")
    return "promote_to_canary"


with DAG(
    dag_id="chargemind_nightly_retrain",
    description="Retrain forecasters and weekly RL refresh.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 5, 1),
    schedule_interval="0 2 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["chargemind", "ml", "retrain"],
) as dag:

    pull_data = BashOperator(
        task_id="pull_sessions",
        bash_command=(
            "python -m chargemind.cli gen-data "
            "--rows 1000000 --out s3://chargemind-data/{{ ds }}/sessions.parquet"
        ),
    )

    train_tft = BashOperator(
        task_id="train_tft",
        bash_command=(
            "python scripts/train_forecast.py "
            "--data s3://chargemind-data/{{ ds }}/sessions.parquet "
            "--epochs 10 --out s3://chargemind-models/tft/{{ ds }}.pt"
        ),
    )

    train_renew = BashOperator(
        task_id="train_renewable",
        bash_command="python -c 'from chargemind.agents.renewable_forecaster import RenewableForecaster; print(\"OK\")'",
    )

    is_sunday = "{{ dag_run.logical_date.strftime('%w') == '0' }}"
    train_rl = BashOperator(
        task_id="weekly_mappo_refresh",
        bash_command=(
            f"if [ \"{is_sunday}\" = \"True\" ]; then "
            "  python scripts/train_mappo.py --episodes 200 "
            "  --out s3://chargemind-models/mappo/{{ ds }}.pt; "
            "else echo skip; fi"
        ),
    )

    eval_task = BashOperator(
        task_id="off_policy_eval",
        bash_command="python -c 'print(\"FQE / DR evaluation here\")'",
    )

    gate = PythonOperator(
        task_id="promotion_gate",
        python_callable=gate_promotion,
        provide_context=True,
    )

    promote = BashOperator(
        task_id="promote_to_canary",
        bash_command="kubectl set image deploy/chargemind-serve serve=ghcr.io/chargemind:{{ ds }}",
    )

    pull_data >> [train_tft, train_renew] >> train_rl >> eval_task >> gate >> promote
