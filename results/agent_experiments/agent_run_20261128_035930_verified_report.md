# RAN-GPT Verified Capacity Planning Report

## 1. Engineering verification

**Status: VERIFIED — simulation only**

- Engineering checks passed: 34/34
- Independent validator: approved
- Failed constraints: 0
- Human authorization is required before any real infrastructure action.

## 2. Simulation configuration

- Timestamp: 2026-11-23T18:00:00
- Forecasting model: xgboost
- Propagation model: sionna
- Resource allocation policy: max_throughput
- Small-cell association bias: 0.00 dB
- Search strategy: greedy
- Forecast mode: held_out_prediction_replay
- Demand reconstruction: historical_mean

## 3. Infrastructure recommendation

**Selected sites: S1, S6, S9**

- Additional small cells: 3
- Permitted budget: 3
- Existing macro cells: 7
- Total cells after deployment: 10
- Available PRBs after deployment: 1060

| Site | X (m) | Y (m) | Height (m) |
|---|---:|---:|---:|
| S1 | 125.00 | 125.00 | 10.00 |
| S6 | 375.00 | 375.00 | 10.00 |
| S9 | 125.00 | 625.00 | 10.00 |

## 4. Verified network performance

| Metric | Baseline | Proposed |
|---|---:|---:|
| Predicted demand (Mbps) | 1164.81 | 1164.81 |
| Throughput (Mbps) | 803.17 | 881.66 |
| Unmet demand (Mbps) | 361.64 | 283.16 |
| Traffic satisfaction (%) | 68.95 | 75.69 |
| User satisfaction (%) | 75.25 | 79.31 |
| Satisfaction fairness | 0.7594 | 0.7990 |
| 5th-percentile throughput (Mbps) | 0.0000 | 0.0000 |
| Overloaded cells | 6 | 5 |
| Resource deficit (PRBs) | 982.20 | 725.16 |
| Maximum offered load (%) | 449.52 | 339.06 |
| Median SINR (dB) | 13.29 | 12.88 |

## 5. Quantitative improvements

- Throughput gain: 78.49 Mbps (9.77%)
- Unmet demand reduction: 78.49 Mbps (21.70%)
- Traffic satisfaction gain: 6.74 percentage points
- User satisfaction gain: 4.06 percentage points
- Resource deficit reduction: 257.04 PRBs

## 6. Remaining congestion and trade-offs

- Relieved overloaded cells: M5
- Remaining overloaded cells: M2, M3, M4, M6, M7
- Newly overloaded cells: None

The deployment improves network capacity but does not eliminate all congestion.

**Lower-tail performance warning:** The fifth-percentile throughput remains zero. Aggregate throughput improvements do not guarantee adequate service for the lowest-performing users.

Median SINR decreases despite improved aggregate throughput. Infrastructure capacity and radio-link quality should therefore be evaluated separately.

Maximum-throughput allocation prioritizes resource-efficient traffic service and does not guarantee per-user fairness.

## 7. Constraint validation

| Constraint | Actual | Required | Status |
|---|---|---|---|
| valid_candidate_list | list | list of candidate ID strings | PASS |
| unique_candidate_sites | 3 | 3 | PASS |
| valid_candidate_sites | [] | no invalid candidate IDs | PASS |
| deployment_budget | 3 | 3 | PASS |
| simulation_convergence | True | True | PASS |
| minimum_traffic_satisfaction | 75.6909 | 50.0 | PASS |
| minimum_user_satisfaction | 79.3103 | 10.0 | PASS |
| positive_unmet_demand_reduction | 78.4851 | greater than 0 Mbps | PASS |

## 8. Computational efficiency

- Evaluated configurations: 43
- Possible configurations: 576
- Search-space reduction: 92.53%
- Search runtime: 0.2088 s
- Optimization tool runtime: 0.2298 s
- Optimization verification simulations: 2
- Optimization simulations: 45
- Total workflow simulations: 48
- LLM calls: 4
- Engineering tool calls: 3
- LLM runtime: 180.5976 s
- Engineering runtime: 0.2929 s
- End-to-end agent runtime: 180.8940 s

The search does not guarantee global optimality.

## 9. Simulation limitations

- The network and traffic data are synthetic.
- Forecasts are retrospective held-out predictions, not live forecasts.
- User demand is reconstructed from historical spatial demand profiles.
- The simulator includes load-dependent inter-cell interference.
- Detailed time-varying mobility and radio-channel evolution are not modeled.
- Resource allocation uses simplified fractional PRB scheduling.
- No real-world network deployment or measurement validation has been performed.
- Results are conditional on the selected allocation policy and simulation assumptions.

## 10. Final engineering decision

The proposed deployment of S1, S6, S9 satisfies the specified constraints for the evaluated synthetic traffic snapshot.

This is a simulation-based recommendation, not authorization to deploy infrastructure.

---

Report generated deterministically from verified engineering tool results.