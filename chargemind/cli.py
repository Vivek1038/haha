"""Command-line entry points (thin wrappers around scripts/*).

These exist so that `pip install -e .` exposes:
  chargemind-gen
  chargemind-train-forecast
  chargemind-train-rl
  chargemind-simulate
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _run(script: str) -> None:
    path = SCRIPTS / script
    sys.argv[0] = str(path)
    runpy.run_path(str(path), run_name="__main__")


def gen_data() -> None:
    _run("generate_synthetic_data.py")


def train_forecast() -> None:
    _run("train_forecast.py")


def train_rl() -> None:
    _run("train_mappo.py")


def simulate() -> None:
    _run("run_simulation.py")
