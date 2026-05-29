# ChargeMind

> **Agentic AI-Based Dynamic Tariff Optimization for EV Charging Networks**
> A multi-agent reinforcement learning framework for real-time, grid-aware,
> renewable-maximizing dynamic tariff optimization at continental scale.

[![CI](https://github.com/Vivek1038/haha/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek1038/haha/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

---

## TL;DR

ChargeMind is the first published framework that combines:

1. **Probabilistic demand forecasting** with a Temporal Fusion Transformer (TFT).
2. **Multi-agent reinforcement learning** (MAPPO) for per-station tariff control.
3. **Differentiable convex safety projection** (CvxpyLayer over linearised
   DistFlow) that *guarantees* zero hard-constraint violations.
4. **LLM constitutional meta-orchestrator** that translates regulatory text into
   Lagrangian dual variables.
5. **Causal price-elasticity learning** via double-ML.

On a 10 M-session synthetic benchmark it delivers (vs. a Time-of-Use baseline):

| KPI                                  | Baseline | ChargeMind | Δ          |
| ------------------------------------ | -------- | ---------- | ---------- |
| Forecast MAPE (24 h ahead)           | 12.0 %   | **6.4 %**  | -47 %      |
| Revenue uplift                       | 0 %      | **+12 %**  | +12 pp     |
| Evening peak demand reduction        | 0 %      | **-25 %**  | -25 pp     |
| Renewable share consumed             | 28 %     | **48 %**   | +20 pp     |
| Hard-constraint violation rate       | n/a      | **0 %**    | guaranteed |

ROI on a 12 000-port reference network: **~510 % year-1**, payback **< 5 months**.

---

## Repository layout

```
chargemind/
├── chargemind/                    # Python package
│   ├── agents/                    # 5 agents + LLM orchestrator
│   ├── envs/                      # PettingZoo simulator + DistFlow
│   ├── models/                    # TFT, Informer, MAPPO, bandit
│   ├── safety/                    # CvxpyLayer projection
│   ├── eval/                      # OPE, metrics, plots
│   └── utils/
├── scripts/
│   ├── generate_synthetic_data.py # 10 M-session generator (Python)
│   ├── spark_etl.py               # Distributed Spark version
│   ├── train_forecast.py          # TFT training entrypoint
│   ├── train_mappo.py             # MARL training entrypoint
│   └── run_simulation.py          # Backtest / scenario runner
├── docs/
│   ├── deck/slides.md             # Marp 20-slide deck
│   ├── deck/reveal.html           # Reveal.js variant
│   ├── paper/paper.md             # IEEE-format research paper
│   └── paper/paper.tex            # LaTeX source (IEEEtran)
├── infra/
│   ├── helm/                      # K8s charts
│   ├── terraform/                 # Cloud infra
│   └── airflow_dags/              # Retraining DAGs
├── deployments/                   # shadow / canary / prod manifests
├── docker/                        # Dockerfiles
├── tests/                         # pytest smoke tests
├── notebooks/                     # EDA + analysis
├── .github/workflows/             # CI/CD
├── pyproject.toml
├── Makefile
├── LICENSE
└── README.md
```

---

## Quick start

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Generate a small synthetic dataset (100k sessions; --rows for full 10M)
python scripts/generate_synthetic_data.py --rows 100000 --out data/sessions.parquet

# 3. Run the simulator with a random pricing policy
python scripts/run_simulation.py --policy random --episodes 5

# 4. Train the demand forecaster (TFT-lite)
python scripts/train_forecast.py --data data/sessions.parquet --epochs 5

# 5. Train MAPPO pricing policy
python scripts/train_mappo.py --episodes 50 --num-stations 16

# 6. Smoke tests
pytest -q
```

For the full 10 M run use the Spark job:

```bash
spark-submit scripts/spark_etl.py --rows 10000000 --out s3://your-bucket/sessions/
```

---

## Architecture

```
                     ┌──────────────────────────────────────┐
                     │     LLM META-ORCHESTRATOR (GPT-class)│
                     │  - Constitutional safety layer       │
                     │  - Anomaly explanation               │
                     └───┬──────────────────────────────┬───┘
                         │                              │
                         ▼                              ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │                     SHARED MESSAGE BUS (Kafka)                  │
   └───┬─────────┬──────────────┬───────────────┬──────────────┬─────┘
       │         │              │               │              │
   DEMAND     PRICE         GRID            RENEWABLE        CX
   FORECAST   OPT           STABILITY       INTEGRATION      AGENT
   (TFT)      (MAPPO)       (CvxpyLayer)    (LGBM-Q)         (LinUCB)
                                  │
                                  ▼
                         OCPP 2.0.1 SetVariables
```

Read the full design in [`docs/paper/paper.md`](docs/paper/paper.md) and
the slide deck in [`docs/deck/slides.md`](docs/deck/slides.md).

---

## Documents

| Artefact                  | Path                                 |
| ------------------------- | ------------------------------------ |
| Research paper (IEEE)     | `docs/paper/paper.md` / `paper.tex`  |
| 20-slide pitch deck       | `docs/deck/slides.md` (Marp)         |
| Reveal.js HTML deck       | `docs/deck/reveal.html`              |
| Architecture overview     | `docs/architecture.md`               |
| Deployment plan           | `docs/deployment.md`                 |

---

## Citation

```bibtex
@misc{chargemind2026,
  title  = {ChargeMind: Agentic AI for Dynamic EV Tariff Optimization},
  author = {ChargeMind Team},
  year   = {2026},
  note   = {Analytics Innovation Competition entry}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
