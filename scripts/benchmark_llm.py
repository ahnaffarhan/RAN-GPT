import time

from ollama import Client


MODEL_NAME = "qwen3:8b"

client = Client(
    host="http://localhost:11434"
)

PROMPT = """
A cellular network has a total traffic demand of
1000 Mbps but can only serve 650 Mbps.

Calculate:
1. Unmet demand in Mbps.
2. Traffic satisfaction percentage.

Explain briefly whether adding a small cell could help.
Keep your answer under 60 words.
"""


def benchmark_model(think: bool):

    print("\n" + "=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Thinking enabled: {think}")
    print("=" * 60)

    start_time = time.perf_counter()

    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": PROMPT,
            }
        ],
        think=think,
        stream=False,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 1024,
        },
        keep_alive="10m",
    )

    elapsed_time = time.perf_counter() - start_time

    print("\nResponse:")
    print(response.message.content)

    thinking = getattr(
        response.message,
        "thinking",
        None,
    )

    print("\nPerformance statistics:")
    print(f"Wall-clock time: {elapsed_time:.3f} s")
    print(f"Thinking generated: {bool(thinking)}")
    print(f"Prompt tokens: {response.prompt_eval_count}")
    print(f"Generated tokens: {response.eval_count}")

    if response.eval_duration:
        generation_speed = (
            response.eval_count
            / (response.eval_duration / 1e9)
        )

        print(
            f"Generation speed: "
            f"{generation_speed:.2f} tokens/s"
        )

    if response.load_duration is not None:
        print(
            f"Model load time: "
            f"{response.load_duration / 1e9:.3f} s"
        )

    print(f"Completion reason: {response.done_reason}")

    return {
        "think": think,
        "runtime": elapsed_time,
        "generated_tokens": response.eval_count,
        "thinking_generated": bool(thinking),
    }


def main():

    print("RAN-GPT Local LLM Benchmark")

    # Warm up the model to reduce cold-start effects.
    client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": "Reply with OK.",
            }
        ],
        think=False,
        options={
            "num_ctx": 4096,
            "num_predict": 16,
        },
        keep_alive="10m",
    )

    thinking_result = benchmark_model(think=True)
    non_thinking_result = benchmark_model(think=False)

    speedup = (
        thinking_result["runtime"]
        / non_thinking_result["runtime"]
    )

    reduction = (
        1
        - non_thinking_result["runtime"]
        / thinking_result["runtime"]
    ) * 100

    print("\n" + "=" * 60)
    print("BENCHMARK COMPARISON")
    print("=" * 60)

    print(
        f"Thinking mode: "
        f"{thinking_result['runtime']:.3f} s"
    )

    print(
        f"Non-thinking mode: "
        f"{non_thinking_result['runtime']:.3f} s"
    )

    print(f"Speedup: {speedup:.2f}x")
    print(f"Latency reduction: {reduction:.2f}%")


if __name__ == "__main__":
    main()