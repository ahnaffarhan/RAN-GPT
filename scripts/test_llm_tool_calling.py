import json
import math
import time

from ollama import Client


MODEL_NAME = "qwen3:8b"

client = Client(
    host="http://localhost:11434"
)


def calculate_network_kpis(
    demand_mbps: float,
    throughput_mbps: float,
) -> dict:
    """
    Calculate unmet traffic demand and traffic satisfaction.

    Args:
        demand_mbps: Total offered traffic demand in Mbps.
        throughput_mbps: Total served traffic in Mbps.
    """

    demand_mbps = float(demand_mbps)
    throughput_mbps = float(throughput_mbps)

    if not math.isfinite(demand_mbps):
        raise ValueError("Demand must be finite.")

    if not math.isfinite(throughput_mbps):
        raise ValueError("Throughput must be finite.")

    if demand_mbps <= 0:
        raise ValueError("Demand must be positive.")

    if throughput_mbps < 0:
        raise ValueError("Throughput cannot be negative.")

    if throughput_mbps > demand_mbps:
        raise ValueError("Throughput cannot exceed demand.")

    unmet_demand = demand_mbps - throughput_mbps

    traffic_satisfaction = (
        throughput_mbps / demand_mbps
    ) * 100

    return {
        "demand_mbps": demand_mbps,
        "throughput_mbps": throughput_mbps,
        "unmet_demand_mbps": unmet_demand,
        "traffic_satisfaction_percent": traffic_satisfaction,
    }


def main():

    print("=" * 60)
    print("RAN-GPT LLM TOOL-CALLING TEST")
    print("=" * 60)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a RAN capacity planning assistant. "
                "Always use the available tool for numerical "
                "network KPI calculations. "
                "Do not invent numerical results. "
                "After receiving tool results, explain them "
                "in fewer than 60 words."
            ),
        },
        {
            "role": "user",
            "content": (
                "Our cellular network has a traffic demand "
                "of 1200 Mbps and serves 750 Mbps. "
                "Calculate the unmet demand and traffic "
                "satisfaction using the available tool."
            ),
        },
    ]

    start_time = time.perf_counter()

    # Stage 1: Request a structured tool call.
    response = client.chat(
        model=MODEL_NAME,
        messages=messages,
        tools=[calculate_network_kpis],
        think=False,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 512,
        },
        keep_alive="10m",
    )

    tool_selection_time = (
        time.perf_counter() - start_time
    )

    tool_calls = response.message.tool_calls or []

    print("\nSTAGE 1: TOOL SELECTION")

    if len(tool_calls) != 1:
        raise RuntimeError(
            f"Expected one tool call, received "
            f"{len(tool_calls)}."
        )

    tool_call = tool_calls[0]

    function_name = tool_call.function.name

    arguments = dict(
        tool_call.function.arguments
    )

    print(f"Selected tool: {function_name}")

    print(
        "Arguments:",
        json.dumps(arguments, indent=2),
    )

    print(
        f"Tool selection time: "
        f"{tool_selection_time:.3f} s"
    )

    # Stage 2: Validate the requested tool.
    if function_name != "calculate_network_kpis":
        raise RuntimeError(
            f"Unexpected tool: {function_name}"
        )

    expected_arguments = {
        "demand_mbps",
        "throughput_mbps",
    }

    if set(arguments) != expected_arguments:
        raise RuntimeError(
            "Incorrect tool arguments."
        )

    assert float(arguments["demand_mbps"]) == 1200.0
    assert float(arguments["throughput_mbps"]) == 750.0

    # Stage 3: Execute the Python function.
    print("\nSTAGE 2: PYTHON TOOL EXECUTION")

    execution_start = time.perf_counter()

    result = calculate_network_kpis(
        **arguments
    )

    execution_time = (
        time.perf_counter() - execution_start
    )

    print(
        json.dumps(result, indent=2)
    )

    print(
        f"Execution time: "
        f"{execution_time:.6f} s"
    )

    # Validate numerical correctness.
    assert math.isclose(
        result["unmet_demand_mbps"],
        450.0,
    )

    assert math.isclose(
        result["traffic_satisfaction_percent"],
        62.5,
    )

    # Stage 4: Return the tool result to the LLM.
    messages.append(response.message)

    messages.append(
        {
            "role": "tool",
            "tool_name": function_name,
            "content": json.dumps(result),
        }
    )

    print("\nSTAGE 3: FINAL LLM RESPONSE")

    final_start = time.perf_counter()

    final_response = client.chat(
        model=MODEL_NAME,
        messages=messages,
        think=False,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 256,
        },
        keep_alive="10m",
    )

    final_time = (
        time.perf_counter() - final_start
    )

    print(final_response.message.content)

    total_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    print("Tool selection: PASS")
    print("Argument extraction: PASS")
    print("Python execution: PASS")
    print("Numerical validation: PASS")

    print(
        f"Tool selection latency: "
        f"{tool_selection_time:.3f} s"
    )

    print(
        f"Tool execution latency: "
        f"{execution_time:.6f} s"
    )

    print(
        f"Final response latency: "
        f"{final_time:.3f} s"
    )

    print(
        f"Total agent latency: "
        f"{total_time:.3f} s"
    )

    print(
        "\nReview the final LLM response "
        "for consistency with the tool results."
    )


if __name__ == "__main__":
    main()