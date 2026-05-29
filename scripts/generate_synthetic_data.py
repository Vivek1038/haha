#!/usr/bin/env python
"""Generate synthetic EV charging sessions to a Parquet dataset.

Examples
--------
# 100k row smoke test
python scripts/generate_synthetic_data.py --rows 100000 --out data/sessions.parquet

# Full 10M run (writes per-chunk parquet files into a directory dataset)
python scripts/generate_synthetic_data.py --rows 10000000 --out data/sessions/ --partition
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

from chargemind.data import (
    SynthConfig,
    generate_sessions,
    generate_users,
    generate_stations,
    generate_external_signals,
)

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic EV charging data")
    p.add_argument("--rows", type=int, default=100_000, help="number of sessions to generate")
    p.add_argument("--users", type=int, default=120_000)
    p.add_argument("--stations", type=int, default=1_500)
    p.add_argument("--start-date", default="2022-01-01")
    p.add_argument("--end-date", default="2026-05-01")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-size", type=int, default=250_000)
    p.add_argument("--out", default="data/sessions.parquet",
                   help="Output parquet file (single) or directory (with --partition)")
    p.add_argument("--partition", action="store_true",
                   help="Write a directory dataset partitioned per chunk")
    p.add_argument("--with-aux", action="store_true",
                   help="Also write users / stations / external_signals tables")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SynthConfig(
        rows=args.rows,
        n_users=args.users,
        n_stations=args.stations,
        start_date=args.start_date,
        end_date=args.end_date,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )

    out = Path(args.out)
    if args.partition:
        out.mkdir(parents=True, exist_ok=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)

    console.rule(f"[bold cyan]ChargeMind synth — generating {cfg.rows:,} sessions")
    t0 = time.time()
    writer: pq.ParquetWriter | None = None

    total = 0
    for i, chunk in enumerate(generate_sessions(cfg)):
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if args.partition:
            path = out / f"part-{i:05d}.parquet"
            pq.write_table(table, path, compression="zstd")
        else:
            if writer is None:
                writer = pq.ParquetWriter(out, table.schema, compression="zstd")
            writer.write_table(table)
        total += len(chunk)
        elapsed = time.time() - t0
        rate = total / max(elapsed, 1e-3)
        console.log(f"chunk {i:03d}: +{len(chunk):,} rows  total={total:,}  "
                    f"elapsed={elapsed:6.1f}s  rate={rate:,.0f} rows/s")

    if writer is not None:
        writer.close()

    if args.with_aux:
        console.log("Writing auxiliary tables (users, stations, external_signals)…")
        users = generate_users(cfg)
        stations = generate_stations(cfg)
        ext = generate_external_signals(cfg)

        aux_dir = out.parent if not args.partition else out
        users.to_parquet(aux_dir / "users.parquet", compression="zstd")
        stations.to_parquet(aux_dir / "stations.parquet", compression="zstd")
        ext.to_parquet(aux_dir / "external_signals.parquet", compression="zstd")

    console.rule(f"[bold green]Done — {total:,} rows in {time.time() - t0:,.1f}s")


if __name__ == "__main__":
    main()
