#!/usr/bin/env python
"""Spark version of the synthetic generator + ETL for 10M+ rows.

Submit with:

  spark-submit \
    --master yarn \
    --deploy-mode client \
    --conf spark.sql.shuffle.partitions=400 \
    --packages org.apache.hadoop:hadoop-aws:3.3.4 \
    scripts/spark_etl.py --rows 10000000 --out s3a://bucket/chargemind/sessions/

Design notes
------------
We parallelise along the row dimension by emitting `num_partitions` tasks
each of which calls `chargemind.data.synth._sample_sessions_chunk` for its
slice. Each task receives the *same* small auxiliary tables (stations,
users, external signals) which fit comfortably in memory; only the session
draws are distributed. This is roughly an embarrassingly parallel job but
preserves a global seeding scheme via per-partition derived seeds.
"""
from __future__ import annotations

import argparse
from typing import Iterator

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, FloatType,
    BooleanType, TimestampType,
)

from chargemind.data.synth import (
    SynthConfig,
    generate_external_signals,
    generate_stations,
    generate_users,
    _rng,
    _sample_sessions_chunk,
)

SESSION_SCHEMA = StructType([
    StructField("session_id", StringType(), False),
    StructField("user_id", IntegerType(), False),
    StructField("station_id", IntegerType(), False),
    StructField("connector_id", IntegerType(), False),
    StructField("start_ts", TimestampType(), False),
    StructField("end_ts", TimestampType(), False),
    StructField("plug_duration_min", FloatType(), True),
    StructField("energy_kwh", FloatType(), True),
    StructField("avg_power_kw", FloatType(), True),
    StructField("soc_start_pct", IntegerType(), True),
    StructField("soc_end_pct", IntegerType(), True),
    StructField("tariff_usd_kwh", FloatType(), True),
    StructField("tariff_regime", StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("cancelled_flag", BooleanType(), True),
    StructField("wait_time_min", FloatType(), True),
    StructField("ext_temp_c", FloatType(), True),
    StructField("ext_irr_wm2", FloatType(), True),
    StructField("ext_lmp_usd_mwh", FloatType(), True),
    StructField("ext_renewable_share", FloatType(), True),
    StructField("ext_grid_load_mw", FloatType(), True),
    StructField("ext_traffic_index", FloatType(), True),
    StructField("ext_holiday_flag", BooleanType(), True),
])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=10_000_000)
    p.add_argument("--users", type=int, default=1_200_000)
    p.add_argument("--stations", type=int, default=12_000)
    p.add_argument("--start-date", default="2022-01-01")
    p.add_argument("--end-date", default="2026-05-01")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--partitions", type=int, default=200)
    args = p.parse_args()

    spark = (SparkSession.builder
             .appName("chargemind-synth")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .getOrCreate())
    sc = spark.sparkContext

    cfg = SynthConfig(
        rows=args.rows,
        n_users=args.users,
        n_stations=args.stations,
        start_date=args.start_date,
        end_date=args.end_date,
        seed=args.seed,
    )

    # ---- Build the small auxiliary tables on the driver and broadcast ----
    stations = generate_stations(cfg)
    users = generate_users(cfg)
    signals = generate_external_signals(cfg)
    bc_stations = sc.broadcast(stations)
    bc_users = sc.broadcast(users)
    bc_signals = sc.broadcast(signals)

    rows_per_part = (args.rows + args.partitions - 1) // args.partitions
    start_ts = pd.Timestamp(cfg.start_date, tz="UTC")
    end_ts = pd.Timestamp(cfg.end_date, tz="UTC")

    def gen_partition(idx: int, _: Iterator) -> Iterator[dict]:
        rng = _rng(cfg.seed + 1000 * (idx + 1))
        n = rows_per_part if idx < args.partitions - 1 else (
            args.rows - rows_per_part * (args.partitions - 1)
        )
        if n <= 0:
            return iter([])
        df = _sample_sessions_chunk(
            n=n,
            stations=bc_stations.value,
            users=bc_users.value,
            signals=bc_signals.value,
            rng=rng,
            start_ts=start_ts,
            end_ts=end_ts,
        )
        return df.to_dict(orient="records").__iter__()

    rdd = (sc.parallelize(range(args.partitions), args.partitions)
             .mapPartitionsWithIndex(gen_partition))
    df = spark.createDataFrame(rdd, schema=SESSION_SCHEMA)

    (df.repartition("station_id")
       .write.mode("overwrite")
       .partitionBy("station_id")
       .parquet(args.out))

    spark.stop()


if __name__ == "__main__":
    main()
