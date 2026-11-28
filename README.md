
# RAN-GPT

## Agentic AI for Proactive RAN Capacity Planning Using a Network Digital Twin

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Sionna](https://img.shields.io/badge/Sionna-2.2.0-green)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange)
![LLM](https://img.shields.io/badge/LLM-Qwen3--8B-purple)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-112%20passed-brightgreen)

## 1. Abstract

RAN-GPT is an independent research prototype investigating
agentic AI for proactive radio access network (RAN) capacity
planning.

The system combines statistical wireless channel simulation,
spatial traffic forecasting, a load-coupled network digital
twin, infrastructure optimization, and a locally deployed
large language model.

Given predicted mobile traffic demand and operator-defined
constraints, the system identifies potential capacity
shortages, evaluates candidate small-cell deployments,
and produces independently re-simulated and deterministically
verified infrastructure recommendations.

The LLM acts as an engineering orchestration layer rather
than replacing numerical simulation or optimization.

The prototype investigates how agentic AI could support
future 6G-oriented network planning workflows.

## 2. Research Questions

1. Can machine learning predict spatial mobile traffic
   demand more accurately than persistence forecasting?

2. How do radio resource allocation policies affect
   network capacity, user satisfaction, and fairness?

3. Can computationally efficient search strategies recover
   high-quality infrastructure deployment configurations?

4. Can robust optimization identify deployments that
   perform well across different traffic conditions?

5. Can a tool-calling LLM coordinate network planning
   while respecting engineering and operator constraints?

6. Can deterministic verification reduce the risk of
   unsupported LLM-generated engineering recommendations?

## 3. Key Experimental Results

| Experiment | Observed result |
|---|---:|
| Zone-level forecasting MAE reduction | 26.41% |
| Network-level forecasting MAE reduction | 25.64% |
| Greedy search evaluation reduction | 92.53% |
| Observed greedy optimality gap | 0% |
| Robust mean unmet demand reduction | 16.51% |
| Robust worst-case unmet demand reduction | 22.29% |
| Observed agent runtime reduction | 63.93% |
| Engineering verification | 34/34 checks |
| Automated regression tests | 112 passed |

These results were obtained using synthetic traffic and
the configured simulated network environment.

They should not be interpreted as measured improvements
in an operational commercial RAN.

## 4. System Architecture

```mermaid
flowchart TD

    A[Synthetic Traffic Environment]
    B[Network Topology and Users]
    C[Sionna PHY Channel Simulation]
    D[Channel Gain Cache]
    E[Historical Traffic Dataset]
    F[XGBoost Traffic Forecasting]
    G[User-Level Demand Reconstruction]
    H[Load-Coupled Network Digital Twin]
    I[Congestion Analysis]
    J[Infrastructure Optimization]
    K[Greedy Search]
    L[Exhaustive Search]
    M[Robust Optimization]
    N[Operator Requirements]
    O[Qwen3-8B Agent]
    P[Constrained Tool Registry]
    Q[Deterministic Engineering Verification]
    R[Verified Engineering Report]
    S[Streamlit Dashboard]

    A --> E
    B --> C
    C --> D
    E --> F
    F --> G
    G --> H
    D --> H

    H --> I
    H <--> J

    J --> K
    J --> L
    J --> M

    N --> O
    O <--> P
    P <--> I
    P <--> J

    P --> Q
    N --> Q
    Q --> R

    R --> S
    H --> S
    F --> S
    J --> S
```

### Architectural principle

The LLM determines which engineering tools to execute.
Numerical calculations, simulations, optimization,
constraint enforcement, and final verification are
performed by deterministic software components.

## 5. Network Environment

The prototype models a synthetic urban cellular network
covering one square kilometre.

| Parameter | Value |
|---|---:|
| Simulation area | 1000 m × 1000 m |
| Macro base stations | 7 |
| Candidate small-cell sites | 15 |
| User equipment | 500 |
| Carrier frequency | 3.5 GHz |
| Channel bandwidth | 40 MHz |
| Subcarrier spacing | 30 kHz |
| Subcarriers per PRB | 12 |
| Available PRBs per cell | 106 |
| Macro transmit power | 46 dBm |
| Small-cell transmit power | 30 dBm |
| Macro antenna height | 25 m |
| Small-cell antenna height | 10 m |
| User antenna height | 1.5 m |
| Receiver noise figure | 7 dB |
| Random seed | 42 |

Users are distributed across five spatial traffic zones.

| Zone | Users |
|---|---:|
| Residential | 150 |
| Office | 125 |
| Commercial | 100 |
| Transport | 75 |
| Background | 50 |

The network configuration is defined in:

`configs/network.yaml`

## 6. Wireless Propagation

Two propagation backends are implemented.

### 6.1 Analytical propagation

The analytical backend implements distance-dependent
path loss and probabilistic line-of-sight conditions
based on urban macrocell and microcell models.

Free-space path loss is given by:

$$
PL_{\mathrm{FS}} =
20\log_{10}\left(\frac{4\pi df}{c}\right)
$$

where:

- $d$ is the propagation distance.
- $f$ is the carrier frequency.
- $c$ is the speed of light.

The corresponding linear channel power gain is:

$$
g = 10^{-PL/10}
$$

### 6.2 Sionna PHY propagation

The primary propagation backend uses Sionna PHY with
statistical 3GPP UMa and UMi channel models.

The channel simulation incorporates:

- Distance-dependent path loss.
- Probabilistic LOS and NLOS conditions.
- Shadow fading.
- Multipath channel responses.
- Frequency-domain OFDM channel gains.

The effective channel power gain is averaged across
the simulated OFDM subcarriers.

$$
g_{u,b} =
\frac{1}{K}
\sum_{k=1}^{K}|H_{u,b}[k]|^2
$$

The resulting channel gain matrix has dimensions:

$$
G \in \mathbb{R}^{500 \times 22}
$$

A total of 11,000 user-to-base-station links are cached.

The cache enables repeated evaluation of infrastructure
configurations without regenerating the underlying
channel realization.

Sionna RT site-specific ray tracing is not implemented
in the current capacity planning pipeline.

## 7. Network Digital Twin

### 7.1 Received power

Transmit power is converted from dBm to watts:

$$
P_{\mathrm{W}} =
10^{(P_{\mathrm{dBm}}-30)/10}
$$

Assuming uniform power distribution across the
available PRBs:

$$
P_b^{\mathrm{PRB}} =
\frac{P_b}{N_b}
$$

The received power per PRB is:

$$
P_{u,b}^{\mathrm{RX}} =
P_b^{\mathrm{PRB}}g_{u,b}
$$

### 7.2 User association

Users associate with the active base station providing
the strongest biased received power:

$$
b_u^* =
\arg\max_b
\left(
P_{u,b}^{\mathrm{RX,dBm}}+\beta_b
\right)
$$

where $\beta_b$ is an optional association bias.

### 7.3 Thermal noise

The bandwidth of one PRB is:

$$
B_{\mathrm{PRB}} =
12 \times 30000 =
360000\ \mathrm{Hz}
$$

Receiver noise power is calculated as:

$$
N_{\mathrm{dBm}} =
-174 + 10\log_{10}(B_{\mathrm{PRB}})+NF
$$

For the configured network, the noise power per PRB
is approximately -111.44 dBm.

### 7.4 Load-dependent SINR

The digital twin accounts for interference generated
by other active cells.

$$
\gamma_{u,b} =
\frac{P_b^{\mathrm{PRB}}g_{u,b}}
{N+\sum_{j\neq b}
\rho_j P_j^{\mathrm{PRB}}g_{u,j}}
$$

where $\rho_j$ represents the resource activity
factor of interfering cell $j$.

### 7.5 Spectral efficiency

A simplified effective spectral efficiency model is
derived from Shannon capacity:

$$
\eta_u =
\min\left(
\eta_{\max},
\alpha\log_2(1+\gamma_u)
\right)
$$

The configured default values are:

- Efficiency factor: 0.65.
- Maximum spectral efficiency: 7.4063 bit/s/Hz.

This is an engineering approximation rather than a
calibrated MCS, BLER, or link adaptation model.

### 7.6 Radio resource demand

The achievable rate per PRB is:

$$
R_u^{\mathrm{PRB}} =
B_{\mathrm{PRB}}\eta_u
$$

The fractional PRB requirement for user $u$ is:

$$
n_u^{\mathrm{req}} =
\frac{D_u}{R_u^{\mathrm{PRB}}}
$$

The offered load of cell $b$ is:

$$
L_b =
\frac{
\sum_{u:b_u^*=b}n_u^{\mathrm{req}}
}{
N_b
}
$$

Offered load can exceed 100 percent, while actual
resource utilization remains bounded by the available
radio resources.

### 7.7 Iterative load coupling

Interference affects spectral efficiency, which
affects resource demand and cell utilization.

Cell utilization subsequently affects interference.

The digital twin resolves this dependency using
an iterative fixed-point procedure with damping:

$$
\rho_b^{(t+1)} =
(1-\delta)\rho_b^{(t)}
+\delta\hat{\rho}_b^{(t)}
$$

where $\hat{\rho}_b^{(t)}$ is the utilization obtained
from the current resource allocation.

The default convergence tolerance is $10^{-4}$,
with a maximum of 100 iterations.

### 7.8 Resource allocation

Three allocation policies are implemented:

- Proportional demand-based allocation.
- Max-min PRB allocation.
- Max-throughput allocation.

The simulator calculates delivered throughput,
unmet demand, traffic satisfaction, user satisfaction,
resource utilization, and fairness.

The current implementation uses fractional PRBs
and simplified single-stream transmission.

## 8. Traffic Forecasting

### 8.1 Synthetic dataset

| Property | Value |
|---|---:|
| Historical duration | 90 days |
| Temporal resolution | 15 minutes |
| Time intervals | 8,640 |
| Spatial zones | 5 |
| Zone-level observations | 43,200 |
| User-time observations | 4,320,000 |

The traffic generator models application-specific demand,
daily activity cycles, weekday and weekend differences,
spatial hotspots, stochastic variation, and gradual
traffic growth.

### 8.2 Feature engineering

The forecasting model uses:

- Historical demand lags.
- Rolling demand statistics.
- Time-of-day features.
- Day-of-week features.
- Cyclical calendar encoding.
- Spatial zone indicators.

Rolling statistics are shifted to prevent direct
access to the current target observation.

The dataset is divided chronologically into training,
validation, and test periods.

### 8.3 Forecasting models

The primary model is XGBoost regression.

Persistence forecasting serves as the baseline:

$$
\hat{D}_{t+1}=D_t
$$

### 8.4 Held-out forecasting results

#### Zone-level evaluation

| Metric | Persistence | XGBoost |
|---|---:|---:|
| MAE (Mbps) | 26.37 | 19.40 |
| RMSE (Mbps) | 40.04 | 29.56 |
| WAPE (%) | 19.96 | 14.69 |

Zone-level MAE reduction: **26.41%**.

#### Network-level evaluation

| Metric | Persistence | XGBoost |
|---|---:|---:|
| MAE (Mbps) | 67.07 | 49.87 |
| RMSE (Mbps) | 88.73 | 66.88 |
| WAPE (%) | 10.15 | 7.55 |

Network-level MAE reduction: **25.64%**.

Network-level metrics are calculated after aggregating
zone predictions at each timestamp.

### 8.5 User-level demand reconstruction

Spatial demand forecasts must be converted into
individual user demands before network simulation.

Historical user demand is used to calculate normalized
weights within each spatial zone:

$$
w_{u,z} =
\frac{\bar{D}_{u,z}}
{\sum_{v\in z}\bar{D}_{v,z}}
$$

The reconstructed user demand is:

$$
\hat{D}_u =
w_{u,z}\hat{D}_z
$$

This conserves the predicted aggregate demand of
each zone.

An alternative activity-aware reconstruction method
was also evaluated. It improved active-user estimation
but produced less accurate cell-load estimates in the
six diagnostic scenarios.

The historical-mean method was retained for the
capacity planning experiments.

## 9. Infrastructure Optimization

### 9.1 Optimization objective

Given a candidate deployment set $S$, the primary
optimization objective is to minimize unmet demand:

$$
\min_S U(S)
$$

where:

$$
U(S) =
\sum_u \max(0,D_u-T_u(S))
$$

subject to:

$$
S\subseteq C
$$

$$
|S|\leq K
$$

where:

- $C$ is the set of candidate small-cell sites.
- $K$ is the maximum deployment budget.
- $T_u(S)$ is the delivered user throughput.

The current budget is expressed as the number of
additional small cells rather than monetary cost.

### 9.2 Exhaustive search

All deployment combinations within the configured
budget are evaluated.

For 15 candidate sites and a maximum of three
deployments:

$$
\sum_{k=0}^{3}\binom{15}{k}=576
$$

Exhaustive search provides an optimal reference
within the configured finite search space.

### 9.3 Greedy search

Greedy search incrementally selects the candidate
site providing the largest marginal reduction
in unmet demand.

The tested three-deployment search evaluates:

$$
1+15+14+13=43
$$

configurations, including the baseline.

### 9.4 Search efficiency

| Metric | Exhaustive | Greedy |
|---|---:|---:|
| Evaluated configurations | 576 | 43 |
| Observed optimality gap | Reference | 0% |

Evaluation reduction: **92.53%**.

Greedy search recovered the exhaustive-search
optimum under all three allocation policies for
the tested traffic snapshot.

This is an empirical observation and does not
constitute a general optimality guarantee.

## 10. Allocation Policy Benchmark

The following results use the predicted traffic
snapshot of 23 November 2026 at 18:00, with Sionna
propagation and a three-small-cell deployment budget.

| Metric | Proportional | Max-min PRB | Max-throughput |
|---|---:|---:|---:|
| Throughput (Mbps) | 612.29 | 743.09 | 881.66 |
| Unmet demand (Mbps) | 552.52 | 421.73 | 283.16 |
| Traffic satisfaction (%) | 52.57 | 63.79 | 75.69 |
| User satisfaction (%) | 16.84 | 82.76 | 79.31 |
| Satisfaction fairness | 0.8297 | 0.9370 | 0.7990 |
| Fifth-percentile throughput (kbps) | 16.3 | 24.9 | 0.0 |
| Overloaded cells | 5 | 5 | 5 |

Selected deployments:

- Proportional: S1, S6, S13.
- Max-min PRB: S1, S6, S9.
- Max-throughput: S1, S6, S9.

Max-throughput achieves the highest aggregate
throughput in this scenario.

Max-min PRB allocation provides higher user
satisfaction and satisfaction fairness.

The results illustrate why aggregate capacity
alone is insufficient for evaluating network
service quality.

## 11. Robust Multi-Scenario Optimization

A robust deployment should perform well across
multiple traffic conditions rather than only
one peak-demand snapshot.

The implemented risk-aware objective is:

$$
J(S)=
(1-\lambda)\frac{1}{T}
\sum_{t=1}^{T}U_t(S)
+
\lambda\max_t U_t(S)
$$

where $\lambda$ controls the importance of
worst-case unmet demand.

The robust experiment evaluates six traffic
snapshots and multiple risk weights.

For the balanced-risk configuration:

- Risk weight: 0.5.
- Selected deployment: S1, S6, S13.
- Forecast scenario evaluations: 3,456.
- Actual synthetic scenario evaluations: 3,456.

### Recorded realized performance

| Metric | Baseline | Robust deployment |
|---|---:|---:|
| Mean unmet demand (Mbps) | 311.69 | 260.23 |
| Worst-case unmet demand (Mbps) | 655.59 | 509.47 |

- Mean unmet demand reduction: **16.51%**.
- Worst-case unmet demand reduction: **22.29%**.

These are retrospective development scenarios,
not independent real-world trials or forecasts
issued from a single long-horizon planning origin.

## 12. Agentic AI

The autonomous planning agent uses Qwen3-8B,
executed locally through Ollama.

The agent receives a natural-language planning
request together with structured operator
requirements.

It selects engineering tools, observes their
results, and proceeds towards a verified
infrastructure recommendation.

### Registered engineering tools

| Tool | Purpose |
|---|---|
| `get_network_overview` | Inspect network configuration |
| `forecast_traffic` | Retrieve held-out traffic forecasts |
| `analyze_congestion` | Identify predicted capacity shortages |
| `simulate_deployment` | Evaluate a proposed deployment |
| `optimize_deployment` | Search candidate configurations |
| `optimize_robust_deployment` | Evaluate multi-scenario deployments |
| `validate_recommendation` | Check engineering constraints |

The verified agent currently focuses on
single-snapshot planning. Robust optimization
is available through the engineering backend
but is outside the constrained single-snapshot
agent workflow.

### Agent workflow

```mermaid
flowchart TD

    A[Operator Request]
    B[Structured Requirements]
    C[LLM Tool Selection]
    D[Analyze Congestion]
    E[Optimize Deployment]
    F[Validate Recommendation]
    G{Engineering Checks Passed?}
    H[Deterministic Verified Report]
    I[Unverified or Rejected Report]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G -->|Yes| H
    G -->|No| I
```

## 13. Agent Reliability and Safety

### Configuration locking

The engineering registry preserves consistent
forecasting, propagation, allocation, and
deployment settings across tool executions.

### Constraint enforcement

Operator requirements cannot be silently relaxed
by the LLM.

The registry validates tool arguments, deployment
budgets, candidate identifiers, timestamps,
optimization strategy, and configured QoS thresholds.

### Duplicate-call caching

Equivalent successful engineering requests can
reuse existing results rather than repeating
the same simulation.

### Compact engineering evidence

The agent receives selected engineering evidence
instead of unnecessarily large simulation outputs.

Complete execution evidence is retained for auditing.

### Repeated-loop termination

Repeated tool calls that produce no new engineering
progress can trigger early termination.

### Deterministic verification

The final recommendation is evaluated against
explicit engineering criteria.

A failed verification produces an unverified report
rather than an approved infrastructure recommendation.

### Deterministic reporting

The final verified report is generated directly
from recorded engineering results rather than
relying on the LLM to reproduce numerical values.

All recommendations are simulation-only and
require human authorization before any operational
decision.

## 14. Agent Performance

The following are recorded local execution results.

| Agent version | LLM calls | Runtime (s) | Outcome |
|---|---:|---:|---|
| Original agent | 4 | 180.89 | Completed |
| Earlier verified agent | 12 | 662.41 | Verification incomplete |
| Optimized verified agent | 3 | 65.25 | Completed |

Observed runtime reduction relative to the
original agent: **63.93%**.

The optimized verified agent completed the
required congestion analysis, deployment
optimization, and independent validation stages.

The earlier failed run exposed inconsistent
allocation policies across engineering tools.

This motivated configuration locking and
additional execution safeguards.

The latency results are individual observed runs.
Several implementation changes were introduced
together, and their individual contributions
have not been isolated.

## 15. Interactive Dashboard

The Streamlit dashboard contains five pages.

### Network Overview

- Spatial network topology.
- User distributions.
- Macro base stations.
- Candidate small-cell locations.
- Radio configuration and propagation statistics.

### Traffic Forecasting

- Historical traffic demand.
- Spatial zone selection.
- Held-out forecast visualization.
- Forecasting accuracy and error distributions.

### Capacity Planning

- Configurable deployment budget.
- Allocation policy selection.
- Greedy and exhaustive optimization.
- Baseline and optimized performance.
- Recommended infrastructure visualization.

### AI Agent

- Recorded experiment replay.
- Live local LLM execution.
- Observable engineering tool trace.
- Verification results.
- Downloadable engineering reports.

### Research Experiments

- Forecasting benchmark.
- Allocation policy comparison.
- Search efficiency.
- Robust optimization.
- Agent latency and reliability.

Recorded experiment mode does not execute new
LLM inference or network simulations.

## 16. Repository Structure

```text
RAN-GPT/
├── configs/
│   └── network.yaml
├── dashboard/
│   ├── app.py
│   ├── forecasting_page.py
│   ├── planning_page.py
│   ├── agent_page.py
│   └── experiments_page.py
├── data/
│   ├── processed/
│   └── synthetic/
├── models/
│   └── traffic_xgboost/
├── results/
├── scripts/
├── src/
│   ├── agent/
│   ├── digital_twin/
│   ├── environment/
│   ├── forecasting/
│   ├── optimization/
│   ├── propagation/
│   └── config.py
├── tests/
├── environment.yml
├── requirements-final.txt
├── pytest.ini
└── README.md
```

## 17. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Wireless simulation | Sionna PHY 2.2.0 |
| Tensor computation | PyTorch |
| Numerical computing | NumPy, SciPy |
| Data processing | Pandas |
| Machine learning | XGBoost, scikit-learn |
| Local LLM | Qwen3-8B |
| LLM runtime | Ollama |
| Configuration validation | Pydantic |
| Dashboard | Streamlit |
| Visualization | Plotly, Matplotlib |
| Testing | pytest |

## 18. Installation

The project was developed and tested on an
Apple Silicon MacBook Air with an M1 processor
and 16 GB of unified memory.

### 18.1 Python environment

```bash
conda create -n ran_gpt python=3.12 -y
conda activate ran_gpt
```

Install the recorded Python dependencies:

```bash
python -m pip install -r requirements-final.txt
```

The dependency snapshot reflects the original
macOS development environment. Platform-specific
adjustments may be required.

For XGBoost on macOS, OpenMP may be required:

```bash
brew install libomp
```

### 18.2 Ollama

Ollama is required only for live LLM execution.

Install Ollama and retrieve the model:

```bash
ollama pull qwen3:8b
```

Start the Ollama service if it is not already running:

```bash
ollama serve
```

Check the installed model:

```bash
ollama list
```

The local LLM weights are not included in
the repository.

### 18.3 Dependency verification

```bash
python -m pip check
python -m scripts.check_sionna
```

## 19. Reproducing the Experiments

Execute the following commands from the
repository root.

### Step 1: Generate channel gains

```bash
python -m scripts.generate_channel_cache
python -m scripts.check_channel_cache
```

### Step 2: Generate synthetic traffic

```bash
python -m scripts.generate_traffic_history
```

### Step 3: Prepare forecasting features

```bash
python -m scripts.check_forecasting_features
```

### Step 4: Train and evaluate XGBoost

```bash
python -m scripts.train_xgboost
```

### Step 5: Evaluate forecast integration

```bash
python -m scripts.check_forecast_integration
python -m scripts.compare_reconstruction
```

### Step 6: Evaluate infrastructure optimization

```bash
python -m scripts.run_exhaustive_optimization
python -m scripts.benchmark_search_strategies
python -m scripts.benchmark_allocation_policies
python -m scripts.run_robust_optimization
```

### Step 7: Test the agent infrastructure

```bash
python -m scripts.check_tool_registry
python -m scripts.check_constrained_registry
python -m scripts.check_configuration_lock
python -m scripts.check_efficient_registry
python -m scripts.check_efficient_agent
```

### Step 8: Execute the local LLM agent

Ensure that Ollama is running.

```bash
python -m scripts.run_ran_agent
python -m scripts.run_verified_agent
```

New agent runs generate timestamped experiment files.

The dashboard's historical agent benchmark references
the original recorded experiments. Reproducing new
runs does not automatically replace those historical
benchmark entries.

### Step 9: Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

## 20. Testing

Compile all Python modules:

```bash
python -m compileall -q src dashboard scripts tests
```

Run the regression test suite:

```bash
python -m pytest -q
```

Latest recorded result:

```text
112 passed in 2.89s
```

Additional integration scripts test:

- Channel cache consistency.
- Received power and SINR.
- User association.
- Resource allocation.
- Digital twin convergence.
- Forecast integration.
- Deployment optimization.
- Constraint enforcement.
- Configuration locking.
- Duplicate-call caching.
- Agent loop termination.
- Deterministic engineering verification.

The pytest count does not include every standalone
integration script.

## 21. Research Limitations

The current prototype has several limitations.

1. The network topology and traffic are synthetic.

2. Statistical Sionna PHY channels are used rather
   than site-specific urban ray tracing.

3. Channel gains are cached for a fixed spatial
   user distribution.

4. Radio resource allocation uses simplified
   single-stream transmission and fractional PRBs.

5. Spectral efficiency is not calibrated against
   a detailed MCS and BLER model.

6. User-level demand is reconstructed from
   aggregate spatial forecasts.

7. Forecast evaluation uses held-out retrospective
   prediction replay rather than live forecasting.

8. Deployment cost is represented by the number
   of additional small cells.

9. Greedy optimization has no general guarantee
   of global optimality.

10. Robust planning has been evaluated on a
    limited set of development scenarios.

11. Agent latency experiments consist of a
    limited number of local executions.

12. Engineering verification establishes internal
    consistency and constraint compliance within
    the simulator, not real-world network validity.

13. No commercial RAN measurements or operational
    network interfaces are used.

14. The live Streamlit agent path requires
    additional end-to-end testing.

## 22. Future Research

Potential extensions include:

- Site-specific propagation using Sionna RT.
- Integration with real RAN performance counters.
- Spatial-temporal graph neural networks.
- Probabilistic traffic forecasting.
- Forecast uncertainty propagation.
- Multi-objective capacity and fairness optimization.
- Monetary CAPEX and OPEX modelling.
- Long-horizon infrastructure planning.
- Larger deployment candidate spaces.
- More extensive agent reliability benchmarks.
- Comparison against deterministic orchestration.
- Integration with an existing network digital twin.

## 23. Technical Foundations

The implementation draws on:

- 3GPP TR 38.901 statistical channel models.
- Shannon information theory.
- Load-coupled cellular network modelling.
- Gradient-boosted decision trees.
- Combinatorial infrastructure optimization.
- Risk-aware multi-scenario optimization.
- Tool-calling large language models.

Relevant software documentation:

- Sionna: https://nvlabs.github.io/sionna/
- XGBoost: https://xgboost.readthedocs.io/
- Ollama: https://ollama.com/
- Streamlit: https://docs.streamlit.io/

## 24. Author

**Md. Ahnaf Farhan**

Erasmus Mundus Joint Master's in Communications
Engineering and Data Science (CoDaS)

- Aalto University, Finland
- Grenoble INP – Ensimag, France

Research interests include wireless communications,
network simulation, machine learning, and agentic AI.

## 25. Disclaimer

RAN-GPT is an independent research prototype.

It is not affiliated with TNO, NVIDIA, a commercial
network operator, or a telecommunications equipment
vendor.

It is not a production-ready network management
system or an implementation of a standardized
6G physical layer.

All infrastructure recommendations are generated
for simulated research scenarios and require
human review.
