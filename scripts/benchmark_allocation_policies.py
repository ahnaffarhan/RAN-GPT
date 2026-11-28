import time
from pathlib import Path

import pandas as pd

from src.agent.optimization_tools import (
    OptimizationEngineeringTools,
)


TIMESTAMP = "2026-11-23 18:00:00"

POLICIES = [
    "proportional",
    "max_min",
    "max_throughput",
]

STRATEGIES = [
    "greedy",
    "exhaustive",
]


def main():

    print("=" * 75)
    print("RAN-GPT ALLOCATION POLICY BENCHMARK")
    print("=" * 75)

    tools = OptimizationEngineeringTools()

    records = []

    start = time.perf_counter()

    for policy in POLICIES:

        for strategy in STRATEGIES:

            print(
                f"\nPolicy: {policy} | "
                f"Strategy: {strategy}"
            )

            result = tools.optimize_deployment(
                timestamp=TIMESTAMP,
                max_deployments=3,
                strategy=strategy,
                forecasting_model="xgboost",
                propagation_model="sionna",
                allocation_policy=policy,
                small_cell_bias_db=0.0,
            )

            baseline = result["baseline"]

            optimized = result["optimized"]

            recommendation = result[
                "recommendation"
            ]

            statistics = result[
                "search_statistics"
            ]

            record = {
                "allocation_policy": policy,
                "search_strategy": strategy,

                "selected_sites": "+".join(
                    recommendation[
                        "selected_small_cells"
                    ]
                ),

                "num_deployments": recommendation[
                    "num_selected_small_cells"
                ],

                "total_demand_mbps": optimized[
                    "total_demand_mbps"
                ],

                "baseline_throughput_mbps": baseline[
                    "total_throughput_mbps"
                ],

                "optimized_throughput_mbps": optimized[
                    "total_throughput_mbps"
                ],

                "baseline_unmet_demand_mbps": baseline[
                    "unmet_demand_mbps"
                ],

                "optimized_unmet_demand_mbps": optimized[
                    "unmet_demand_mbps"
                ],

                "baseline_traffic_satisfaction_percent":
                    baseline["traffic_satisfaction_percent"],

                "optimized_traffic_satisfaction_percent":
                    optimized["traffic_satisfaction_percent"],

                "baseline_user_satisfaction_percent":
                    baseline["user_satisfaction_percent"],

                "optimized_user_satisfaction_percent":
                    optimized["user_satisfaction_percent"],

                "baseline_fairness":
                    baseline["satisfaction_fairness"],

                "optimized_fairness":
                    optimized["satisfaction_fairness"],

                "baseline_p5_throughput_mbps":
                    baseline["fifth_percentile_throughput_mbps"],

                "optimized_p5_throughput_mbps":
                    optimized["fifth_percentile_throughput_mbps"],

                "baseline_overloaded_cells":
                    baseline["num_overloaded_cells"],

                "optimized_overloaded_cells":
                    optimized["num_overloaded_cells"],

                "maximum_offered_load_percent":
                    optimized["maximum_offered_load_percent"],

                "evaluated_configurations":
                    statistics["evaluated_configurations"],

                "search_runtime_seconds":
                    statistics["search_runtime_seconds"],

                "converged": optimized["converged"],
            }

            records.append(record)

            print(
                f"Selected sites: "
                f"{record['selected_sites']}"
            )

            print(
                f"Optimized throughput: "
                f"{record['optimized_throughput_mbps']:.2f} Mbps"
            )

            print(
                f"User satisfaction: "
                f"{record['optimized_user_satisfaction_percent']:.2f}%"
            )

            print(
                f"Satisfaction fairness: "
                f"{record['optimized_fairness']:.4f}"
            )

    df = pd.DataFrame(records)

    # Calculate improvement over each policy's
    # corresponding baseline.

    df["throughput_gain_mbps"] = (
        df["optimized_throughput_mbps"]
        - df["baseline_throughput_mbps"]
    )

    df["throughput_gain_percent"] = (
        df["throughput_gain_mbps"]
        / df["baseline_throughput_mbps"]
        * 100
    )

    df["unmet_demand_reduction_percent"] = (
        (
            df["baseline_unmet_demand_mbps"]
            - df["optimized_unmet_demand_mbps"]
        )
        / df["baseline_unmet_demand_mbps"]
        * 100
    )

    df["user_satisfaction_gain_pp"] = (
        df["optimized_user_satisfaction_percent"]
        - df["baseline_user_satisfaction_percent"]
    )

    df["fairness_change"] = (
        df["optimized_fairness"]
        - df["baseline_fairness"]
    )

    # Compare greedy against exhaustive search
    # separately for each allocation policy.

    comparisons = []

    for policy in POLICIES:

        subset = df[
            df["allocation_policy"] == policy
        ]

        greedy = subset[
            subset["search_strategy"] == "greedy"
        ].iloc[0]

        exhaustive = subset[
            subset["search_strategy"] == "exhaustive"
        ].iloc[0]

        regret = (
            greedy["optimized_unmet_demand_mbps"]
            - exhaustive["optimized_unmet_demand_mbps"]
        )

        optimality_gap = (
            regret
            / exhaustive["optimized_unmet_demand_mbps"]
            * 100
            if exhaustive[
                "optimized_unmet_demand_mbps"
            ] > 0
            else None
        )

        comparisons.append({
            "allocation_policy": policy,

            "greedy_sites":
                greedy["selected_sites"],

            "exhaustive_sites":
                exhaustive["selected_sites"],

            "optimality_gap_mbps": regret,

            "optimality_gap_percent":
                optimality_gap,

            "greedy_evaluations":
                greedy["evaluated_configurations"],

            "exhaustive_evaluations":
                exhaustive["evaluated_configurations"],

            "evaluation_reduction_percent": (
                1
                - greedy["evaluated_configurations"]
                / exhaustive["evaluated_configurations"]
            ) * 100,
        })

    comparison_df = pd.DataFrame(comparisons)

    # Save the results.

    output_dir = Path(
        "results/allocation_policy_benchmark"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_dir / "policy_results.csv",
        index=False,
    )

    comparison_df.to_csv(
        output_dir / "search_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("ALLOCATION POLICY PERFORMANCE")
    print("=" * 75)

    columns = [
        "allocation_policy",
        "search_strategy",
        "selected_sites",
        "optimized_throughput_mbps",
        "optimized_unmet_demand_mbps",
        "optimized_traffic_satisfaction_percent",
        "optimized_user_satisfaction_percent",
        "optimized_fairness",
        "optimized_p5_throughput_mbps",
        "optimized_overloaded_cells",
    ]

    print(
        df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("GREEDY VS EXHAUSTIVE SEARCH")
    print("=" * 75)

    print(
        comparison_df
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("BENCHMARK VALIDATION")
    print("=" * 75)

    assert len(df) == 6

    assert df["converged"].all()

    assert df["num_deployments"].le(3).all()

    assert (
        df["optimized_throughput_mbps"]
        <= df["total_demand_mbps"] + 1e-3
    ).all()

    assert (
        comparison_df["optimality_gap_mbps"]
        >= -1e-3
    ).all()

    print("All six configurations evaluated: PASS")
    print("Digital twin convergence: PASS")
    print("Deployment budget compliance: PASS")
    print("Traffic conservation: PASS")
    print("Exhaustive search reference: PASS")

    print(
        f"\nTotal benchmark runtime: "
        f"{time.perf_counter() - start:.4f} s"
    )

    print(f"Results saved to: {output_dir}")

    print("\nALL ALLOCATION POLICY TESTS PASSED")


if __name__ == "__main__":
    main()