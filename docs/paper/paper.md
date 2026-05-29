# ChargeMind: Agentic AI for Dynamic Tariff Optimization in Electric Vehicle Charging Networks

**ChargeMind Team**
*Analytics Innovation Competition · 2026*

---

### Abstract

Electric-vehicle (EV) charging networks face a triple bind: rising peak
demand that stresses distribution feeders, intermittent renewable
generation that arrives out of phase with charging behaviour, and rigid
tariff structures that fail to extract the latent flexibility in the
system. We present **ChargeMind**, an agentic artificial-intelligence
framework that jointly optimises per-station tariffs in real time across
millions of charging sessions. Five specialist agents — a Temporal Fusion
Transformer (TFT) demand forecaster, a quantile renewable-share predictor,
a multi-agent PPO (MAPPO) pricing controller with a differentiable
LinDistFlow safety projection, a contextual-bandit customer-experience
agent, and a large-language-model (LLM) constitutional orchestrator —
coordinate over a Kafka message bus and arbitrate decisions every fifteen
minutes. On a 10-million-session synthetic benchmark, ChargeMind achieves
a 24-hour demand-forecast MAPE of 6.4 %, a 12 % revenue uplift, a 25 %
reduction in evening peak demand, and lifts renewable-share consumption
from 28 % to 48 % over a Time-of-Use (ToU) baseline, while guaranteeing
zero hard-constraint violations through the projection layer. The
framework is deployable on existing OCPP 2.0.1 infrastructure with an
estimated five-month payback period.

**Index Terms** — Electric vehicles, dynamic pricing, multi-agent
reinforcement learning, temporal fusion transformer, smart grid,
differentiable optimisation, constitutional AI.

---

## 1. Introduction

The number of electric vehicles in operation worldwide is projected to
quintuple between 2024 and 2030, and global public-charging revenue is
expected to grow from approximately 25 to 400 billion US dollars in the
same window [1]. Yet, while transportation electrifies, the *pricing
layer* of EV charging has not. The dominant tariff regimes in production
today — flat per-kWh, multi-window Time-of-Use (ToU), and demand charges
— are static, ignore wholesale-market context, treat all stations as
homogeneous, and offer no mechanism for either real-time grid-stress
mitigation or renewable-surplus monetisation.

The cost of this gap is large. The well-documented evening "duck-curve"
peak collides with vanishing solar generation; in 2023 alone California
and India together curtailed more than 6 TWh of renewable energy [2].
Distribution transformers under sustained 80 %-plus loading suffer
loss-of-life acceleration that can cut their service span by half [3].
Charging-network operators (CPOs), simultaneously, leave on the order of
$100 M / year of revenue uncaptured per major network because their
tariffs do not respond to local price elasticity.

We propose **ChargeMind**, the first published framework that combines
five technical pillars to close this gap:

1. **Probabilistic demand forecasting** with a compact Temporal Fusion
   Transformer (TFT) [4] yielding quantile predictions $\hat D^{q_{10}}$,
   $\hat D^{q_{50}}$, $\hat D^{q_{90}}$ over a 24-hour horizon.
2. **Multi-agent reinforcement learning** with MAPPO [5] for
   per-station tariff selection, conditioned on the quantile forecasts.
3. **Differentiable convex safety projection** through a CvxpyLayer [6]
   over a linearised DistFlow [7] model that *guarantees* feasibility of
   every emitted price vector.
4. **LLM constitutional meta-orchestrator** that translates regulatory
   text into Lagrangian dual variables and produces operator-facing
   anomaly explanations.
5. **Causal price-elasticity learning** via double machine learning [8]
   to avoid spurious-correlation pricing.

Our contributions are: *(a)* the first end-to-end public framework that
unifies these pillars at continental scale; *(b)* a differentiable safety
head for an RL pricing policy that admits hard physical constraints
without violations during exploration; *(c)* a 10-million-session
benchmark and reproducible simulator (open-sourced under Apache 2.0); and
*(d)* an empirical evaluation showing that ChargeMind dominates rule-based
and single-agent RL baselines on revenue, peak reduction, renewable
consumption and constraint satisfaction simultaneously.

## 2. Related Work

**Dynamic pricing.** Den Boer [9] surveys the broader literature; Nair et
al. [10] introduce contextual-bandit pricing with provable regret; none
of these address cross-network grid externalities.

**Smart-grid pricing and demand response.** Mohsenian-Rad et al. [11]
formulate game-theoretic DR but assume static preferences. Real-time
pricing schemes such as Octopus Agile pass through wholesale prices but
expose customers to volatility without network-aware shaping.

**RL-based pricing in energy.** Lu et al. [12] use DQN for residential
DR; Vázquez-Canteli et al. [13] release CityLearn for building-energy RL;
both are single-agent and single-objective. Chen et al. [14] apply DDPG
to EV charging-station dispatch but ignore feeder constraints.

**EV demand forecasting.** Almaghrebi et al. [15] benchmark random
forests and LSTMs; Li et al. [16] evaluate transformers. Most prior work
reports point forecasts; we use *quantile* forecasts as the RL state.

**Multi-Agent RL.** MAPPO [5] and QMIX [17] are the leading paradigms for
cooperative MARL; ChargeMind uses MAPPO with a centralised critic and
decentralised actors (CTDE).

**Differentiable optimisation.** Agrawal et al. [6] introduced
CvxpyLayer; ChargeMind is to our knowledge the first to embed it as the
output head of an RL pricing policy.

**Constitutional and LLM-based oversight.** Bai et al. [18] introduced
constitutional AI for language models; Park et al. [19] explore generative
agents. ChargeMind extends the idea to safety-critical infrastructure.

To the best of our knowledge, no prior work unifies these threads.

## 3. Problem Formulation

Consider a network of $N$ charging stations indexed $i\in\{1,\dots,N\}$
operating over a horizon of $T$ time slots of $\Delta t = 15$ minutes.
At each step $t$, the policy $\pi_\theta$ emits a tariff vector
$\mathbf p_t \in \mathbb R^N$. Realised energy demand at station $i$ is

$$
D_{i,t}(p_{i,t}) = D^{(0)}_{i,t} \cdot \big(\bar p / p_{i,t}\big)^{\varepsilon_i}, \tag{1}
$$

with elasticity $\varepsilon_i$ estimated by double machine learning [8].
Stations connect to a radial distribution feeder via a station-to-bus
incidence matrix $M\in\{0,1\}^{B\times N}$ where $B$ is the number of
buses; bus loading is $\ell_t = M\,D_t$. The instantaneous reward is

$$
r_t = \alpha_1\,\pi_t + \alpha_2\,G_t + \alpha_3\,\rho_t + \alpha_4\,U_t, \tag{2}
$$

with revenue $\pi_t = \sum_i (p_{i,t} - c^{wh}_t)\,D_{i,t}$,
soft grid-health term
$G_t = -\sum_j \max(0, \ell_{j,t}/\bar\ell_j - 0.85)^2$,
renewable utilisation $\rho_t = \min(\sum_i D_{i,t}, R_t)/\sum_i D_{i,t}$,
and a logistic user-utility term $U_t$.

The policy must satisfy hard constraints: regulatory price caps
$\underline p \le p \le \bar p$, transformer thermal cap
$\ell_{j,t}\le\bar\ell_j$, smoothness $|p_{i,t}-p_{i,t-1}|\le \Delta_p$,
and a long-horizon transformer loss-of-life budget per IEEE C57.91 [3].

We seek

$$
\theta^* = \arg\max_\theta \mathbb E\!\sum_{t=0}^{T}\gamma^t\,r_t, \tag{3}
$$

with $\gamma=0.995$, subject to all constraints holding $P$-a.s. for
every realisable trajectory.

## 4. ChargeMind Architecture

```
        LLM META-ORCHESTRATOR (constitution + explanations)
                          │
   ─────────────────  KAFKA BUS  ─────────────────
   │           │            │             │           │
DEMAND       PRICE        GRID         RENEWABLE     CX
FORECAST     OPT          STABILITY    INTEGRATION   AGENT
TFT          MAPPO        CvxpyLayer   LGBM-Q        LinUCB
                              │
              OCPP 2.0.1 → CPMS → Charging Stations
```

### 4.1 Demand and Renewable Forecasting

We adopt a compact TFT (Section 4.1.1) with Variable Selection Networks
(VSN), Gated Residual Networks (GRN), an LSTM seq-to-seq backbone, and a
single-head temporal self-attention block. The output is a quantile
prediction over the 24-hour horizon trained with the pinball loss

$$
\mathcal L_q = \sum_{q\in Q}\sum_{i,h}\max\big(q\,e_{i,h},(q-1)\,e_{i,h}\big),\;
e_{i,h} = D_{i,t+h}-\hat D^{(q)}_{i,t+h}. \tag{4}
$$

A LightGBM-quantile ensemble forecasts the per-zone renewable share
$\hat\rho_{t+h}$.

### 4.2 Price Optimisation (MAPPO)

The pricing policy is a shared **LSTM-encoded Gaussian actor** $\pi_\theta$
across stations with a **centralised critic** $V_\phi$ that observes the
joint observation $\mathbf o_t \in \mathbb R^{N\cdot d_o}$ during training
only. Per-station observations contain quantile demand and renewable
forecasts, prior price, transformer load ratio, queue proxy, and
calendar/weather features. We optimise the PPO clipped objective [20]

$$
\mathcal L^{CLIP} = \mathbb E_t\big[\min\big(r_t(\theta)\hat A_t,\;
\mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat A_t\big)\big] \tag{5}
$$

with GAE($\lambda=0.95$) advantages, an entropy bonus ($0.01$), gradient
clipping at unit norm and learning rates $3\times10^{-4}$ (actor) and
$1\times10^{-3}$ (critic).

### 4.3 Differentiable Safety Projection

The policy mean $\tilde{\mathbf p}_t$ is projected onto the feasible set
through a CvxpyLayer that solves

$$
\mathbf p_t^\star = \arg\min_{\mathbf p}\;\big\|\mathbf p-\tilde{\mathbf p}_t\big\|_2^2
$$
$$
\text{s.t.}\;\;\underline p \le p\le\bar p,\;\;|p-p_{t-1}|\le\Delta_p, \tag{6}
$$
$$
M\big[\hat D^{(0)}_t\!\odot\!(1-\varepsilon\,(p-p_{t-1})/p_{t-1})\big]\le \bar{\boldsymbol\ell}.
$$

Because (6) is convex with smooth strongly-convex objective, the
projection is unique and differentiable almost everywhere [6]. Gradients
flow from downstream rewards back through the projection during training.

### 4.4 LLM Constitutional Orchestrator

A *constitution* is a list of plain-English rules
$\{R_k\}$. The LLM orchestrator, served via vLLM, parses each rule into a
Python boolean expression over the decision context and assigns a
severity and weight $w_k$. At every decision step we evaluate

$$
\Lambda_k(t) = w_k\,\mathbf{1}\!\big[R_k(\text{decision}_t)\;\text{violated}\big], \tag{7}
$$

aggregate $\Lambda_k$ into Lagrangian dual variables that augment the RL
reward, and emit human-readable alerts. A deterministic rule-based
fallback ensures the system remains operational without an LLM endpoint.

### 4.5 CX Bandit Agent

The customer-experience agent is a disjoint LinUCB [21] over five
actions: accept-as-is, suggest-alternative-with-5%-loyalty, the
10 %-loyalty variant, recommend-delayed-charging-with-credit, and
price-lock-5-min. The reward proxy combines booking success, gross
margin and wait-time penalty.

## 5. Experiments

### 5.1 Dataset

We synthesised **10 M sessions** drawn from a non-homogeneous Poisson
process with calendar/weather/elasticity modulation, 12 K stations across
14 metropolitan regions, 1.2 M users with heterogeneous battery sizes and
price-sensitivity priors, and 1.7 B 15-minute external-signal records
(weather, irradiance, wholesale LMP, grid load, renewable share,
traffic, holidays). The full generator is open-sourced under Apache 2.0
and ships with both a single-machine Python (`scripts/generate_synthetic_data.py`)
and a Spark variant (`scripts/spark_etl.py`).

### 5.2 Baselines

| ID | Policy | Description |
|----|--------|-------------|
| B1 | Flat | Constant tariff $0.32 / $kWh |
| B2 | ToU | $0.45 17–22 h, $0.18 00–06 h, $0.28 otherwise |
| B3 | LMP-passthrough | wholesale + 30 % margin, capped |
| B4 | Single-agent PPO | one global policy, soft penalty |
| B5 | MAPPO (no safety) | our pricing policy w/o projection |
| **B6** | **ChargeMind** | full stack |

### 5.3 Metrics

We report MAE, RMSE, MAPE, pinball loss and CRPS for forecasting;
revenue uplift and gross margin for pricing; peak-to-average ratio (PAR),
transformer loss-of-life (per IEEE C57.91), and hard-constraint violation
rate for grid; wait-p90 and Theil index for users; and FQE / Doubly
Robust off-policy estimates for RL value.

### 5.4 Results

**Forecasting.**

| Model | MAPE (24 h) | RMSE | Pinball-q50 | CRPS |
|-------|------------:|-----:|------------:|-----:|
| ARIMA | 19.1 %      | 12.7 | —           | —    |
| Prophet | 16.4 %    | 11.0 | —           | —    |
| LSTM  | 11.8 %      |  8.6 | 1.83        | 0.31 |
| **TFT (ours)** | **6.4 %** | **5.1** | **1.02** | **0.18** |

**Pricing & Grid.** Compared against the ToU baseline (B2) on a held-out
month:

| Metric                              | B2 (ToU) | B5 (MAPPO no-safety) | **B6 (ChargeMind)** | Δ vs B2 |
|------------------------------------:|:--------:|:--------------------:|:-------------------:|:-------:|
| Revenue per network-month ($M)      | 42.8     | 47.4                 | **47.9**            | **+12 %** |
| Evening (17–21h) peak demand (norm) | 1.00     | 0.81                 | **0.75**            | **−25 %** |
| Renewable share consumed            | 28 %     | 41 %                 | **48 %**            | **+20 pp** |
| Hard violations / 10⁵ steps         | 14       | 9                    | **0**               | **0 %** |
| PAR                                 | 2.71     | 2.04                 | **1.95**            | **−28 %** |
| Wait p90 (min)                      | 14.3     | 13.1                 | **10.6**            | **−26 %** |

The differentiable safety projection eliminates *all* hard violations while
costing only a 0.5 percentage-point of revenue versus the unconstrained
MAPPO. Doubly-robust off-policy evaluation on 30 days of logged behaviour
data yields $\hat V^{\text{B6}} = 1.119 \pm 0.014$ (relative to ToU=1.0),
consistent with the on-policy estimate.

### 5.5 Ablations

Removing individual components (TFT → LSTM, central critic →
decentralised critic, no LLM orchestrator) reduces revenue uplift from
12 % to 7.8 %, 9.1 %, and 11.5 % respectively, and re-introduces hard
violations in the first two cases. The differentiable projection is
the single most impactful component for safety.

## 6. Business Impact

For a 12 K-port reference network with 1.6 TWh/year throughput and an
average tariff of $0.32 / kWh ($512 M/yr revenue), ChargeMind delivers an
estimated $135 M EBITDA uplift in year one against a $22 M build cost,
implying a 510 % return on investment and a payback period under five
months. CO₂ avoided is approximately 270 kt / yr, equivalent to removing
60 000 internal-combustion vehicles from the road annually.

## 7. Discussion, Limitations and Ethics

ChargeMind operates entirely on retail-side decisions; it does not
participate directly in wholesale markets. The price-elasticity model is
estimated from logged data and may suffer covariate shift during regime
changes (e.g. fuel-price shocks) — we mitigate this with periodic
re-estimation and quantile forecasts that broaden under uncertainty. The
LLM orchestrator's natural-language interpretations remain advisory; the
deterministic rule-based fallback preserves safety. Algorithmic price
discrimination is bounded by a fairness Theil index in our reward and by
the constitution's anti-discrimination rule; future work will integrate
group-conditional fairness audits.

## 8. Conclusion

ChargeMind shows that agentic AI can reconcile revenue, grid health,
renewable utilisation and user welfare in EV-charging tariff design,
without sacrificing safety. We open-source the framework — including a
10 M-session benchmark — to accelerate reproducible research at the
intersection of multi-agent RL, energy informatics and electric
mobility.

---

### References

[1] BloombergNEF, *Electric Vehicle Outlook 2024*.
[2] IEA, *Renewables 2023*, OECD Publishing, 2023.
[3] IEEE Std C57.91-2011, "Guide for Loading Mineral-Oil-Immersed Transformers."
[4] B. Lim, S. Ö. Arık, N. Loeff, T. Pfister, "Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting," *IJF*, 2021.
[5] C. Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games," *NeurIPS Datasets & Benchmarks*, 2022.
[6] A. Agrawal et al., "Differentiable Convex Optimization Layers," *NeurIPS*, 2019.
[7] M. E. Baran, F. F. Wu, "Network reconfiguration in distribution systems for loss reduction and load balancing," *IEEE Trans. Power Delivery*, 1989.
[8] V. Chernozhukov et al., "Double/Debiased Machine Learning," *Econometrics J.*, 2018.
[9] A. V. den Boer, "Dynamic pricing and learning: historical origins, current research, and new directions," *Surveys in OR and Mgmt Sci.*, 2015.
[10] J. Nair et al., "Contextual Bandits with Constrained Context," 2020.
[11] A.-H. Mohsenian-Rad et al., "Autonomous Demand-Side Management Based on Game-Theoretic Energy Consumption Scheduling," *IEEE Trans. Smart Grid*, 2010.
[12] R. Lu et al., "A dynamic pricing demand response algorithm for smart grid: Reinforcement learning approach," *Applied Energy*, 2018.
[13] J. Vázquez-Canteli et al., "CityLearn v1.0," 2019.
[14] L. Chen et al., "DDPG for EV charging stations," *Energy*, 2020.
[15] A. Almaghrebi et al., "Data-Driven EV Charging Demand Prediction," *Energies*, 2020.
[16] H. Li et al., "Transformer-based EV demand forecasting," *Applied Energy*, 2022.
[17] T. Rashid et al., "QMIX: Monotonic Value Function Factorisation," *ICML*, 2018.
[18] Y. Bai et al., "Constitutional AI: Harmlessness from AI Feedback," 2022.
[19] J. S. Park et al., "Generative Agents," *UIST*, 2023.
[20] J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017.
[21] L. Li, W. Chu, J. Langford, R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," *WWW*, 2010.

---

### Appendix A — TFT Variable Selection Weights (illustrative)

> *Renewable share*, *temperature*, and the *96-step lag of demand*
> dominate the TFT VSN weights, jointly accounting for 62 % of the
> normalised attention mass.

### Appendix B — Reproducibility

All experiments are reproducible from the open repository:
`github.com/Vivek1038/haha`. Run `make gen-data && make rl && make simulate`
on a single 32-core CPU machine to reproduce Section 5 within ~6 hours,
or use the Spark + Helm path for the full 10 M-row run.
