import json
import time

from dataclasses import dataclass
from typing import Any

from ollama import Client

from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tool_registry import ToolRegistry


@dataclass
class AgentResult:
    """
    Complete result of one autonomous agent session.
    """

    user_request: str
    final_response: str
    model: str
    status: str
    num_llm_calls: int
    num_tool_calls: int
    llm_runtime_seconds: float
    tool_runtime_seconds: float
    total_runtime_seconds: float
    prompt_tokens: int
    generated_tokens: int
    execution_history: list[dict]
    execution_summary: dict
    messages: list[dict]

    def to_dict(self) -> dict:

        return {
            "user_request": self.user_request,
            "final_response": self.final_response,
            "model": self.model,
            "status": self.status,
            "num_llm_calls": self.num_llm_calls,
            "num_tool_calls": self.num_tool_calls,
            "llm_runtime_seconds":
                self.llm_runtime_seconds,
            "tool_runtime_seconds":
                self.tool_runtime_seconds,
            "total_runtime_seconds":
                self.total_runtime_seconds,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "execution_history": self.execution_history,
            "execution_summary": self.execution_summary,
            "messages": self.messages,
        }


class RANAgent:
    """
    Autonomous RAN capacity planning agent using
    Ollama and deterministic engineering tools.
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        host: str = "http://localhost:11434",
        registry: ToolRegistry | None = None,
        max_iterations: int = 12,
        max_tool_calls: int = 20,
        context_window: int = 16384,
        max_output_tokens: int = 2048,
        temperature: float = 0.0,
        verbose: bool = True,
    ):

        if max_iterations <= 0:
            raise ValueError(
                "max_iterations must be positive."
            )

        self.model = model

        self.client = Client(
            host=host,
            timeout=180.0,
        )

        self.registry = (
            registry
            if registry is not None
            else ToolRegistry(
                max_tool_calls=max_tool_calls,
            )
        )

        self.max_iterations = max_iterations
        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.verbose = verbose

    def _log(self, message: str) -> None:

        if self.verbose:
            print(message, flush=True)

    def _chat(
        self,
        messages: list,
        enable_tools: bool = True,
    ):

        arguments = {
            "model": self.model,
            "messages": messages,
            "think": False,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.context_window,
                "num_predict": self.max_output_tokens,
            },
        }

        if enable_tools:

            arguments["tools"] = (
                self.registry.get_callable_tools()
            )

        return self.client.chat(**arguments)

    @staticmethod
    def _serialize_message(message: Any) -> dict:

        if isinstance(message, dict):
            return message

        return message.model_dump(
            exclude_none=True
        )

    @staticmethod
    def _compact_tool_result(
        response: dict,
    ) -> dict:

        """
        Reduce repetitive information sent to the LLM.

        The complete engineering result remains
        available in the registry execution history.
        """

        compact = {
            key: value
            for key, value in response.items()
            if key != "result"
        }

        result = response.get("result")

        if result is None:

            compact["result"] = None

            return compact

        result = dict(result)

        tool_name = response.get("tool_name")

        # Congestion reports contain detailed cell
        # records. Preserve the most relevant fields.

        if tool_name == "analyze_congestion":

            cells = result.get(
                "cells_ranked_by_congestion",
                [],
            )

            result["cells_ranked_by_congestion"] = [
                {
                    key: cell[key]
                    for key in [
                        "station_id",
                        "offered_load_percent",
                        "resource_deficit_prbs",
                        "congestion_status",
                        "associated_users",
                        "demand_mbps",
                        "throughput_mbps",
                        "unmet_demand_mbps",
                    ]
                    if key in cell
                }
                for cell in cells
            ]

        # Preserve scenario performance but omit
        # risk sensitivity details unless another
        # tool or request requires them.

        if tool_name == "optimize_robust_deployment":

            sensitivity = result.get(
                "risk_sensitivity",
                [],
            )

            result["risk_sensitivity"] = [
                {
                    "risk_weight":
                        item["risk_weight"],

                    "selected_small_cells":
                        item["selected_small_cells"],

                    "robust_objective":
                        item["robust_objective"],
                }
                for item in sensitivity
            ]

        compact["result"] = result

        return compact

    def run(
        self,
        user_request: str,
    ) -> AgentResult:

        if (
            not isinstance(user_request, str)
            or not user_request.strip()
        ):
            raise ValueError(
                "A non-empty user request is required."
            )

        start = time.perf_counter()

        self.registry.reset_execution_history()

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_request,
            },
        ]

        llm_calls = 0
        llm_runtime = 0.0
        prompt_tokens = 0
        generated_tokens = 0

        final_response = ""
        status = "iteration_limit_reached"

        self._log("\n" + "=" * 65)
        self._log("RAN-GPT AUTONOMOUS AGENT")
        self._log("=" * 65)

        self._log(
            f"Model: {self.model}"
        )

        self._log(
            f"Available tools: "
            f"{self.registry.num_tools}"
        )

        self._log(
            f"\nOperator request:\n{user_request}"
        )

        for iteration in range(
            1,
            self.max_iterations + 1,
        ):

            self._log(
                f"\n--- Agent iteration "
                f"{iteration} ---"
            )

            llm_start = time.perf_counter()

            response = self._chat(
                messages=messages,
                enable_tools=True,
            )

            elapsed = (
                time.perf_counter() - llm_start
            )

            llm_calls += 1
            llm_runtime += elapsed

            prompt_tokens += int(
                response.prompt_eval_count or 0
            )

            generated_tokens += int(
                response.eval_count or 0
            )

            self._log(
                f"LLM response time: "
                f"{elapsed:.3f} s"
            )

            message = response.message

            messages.append(
                self._serialize_message(message)
            )

            tool_calls = message.tool_calls or []

            # No tool calls means the model is
            # attempting to finish its response.

            if not tool_calls:

                final_response = (
                    message.content or ""
                ).strip()

                status = (
                    "completed"
                    if final_response
                    else "empty_response"
                )

                break

            self._log(
                f"Requested tools: {len(tool_calls)}"
            )

            # Execute every requested tool through
            # the controlled registry.

            for tool_call in tool_calls:

                function = tool_call.function

                tool_name = function.name

                arguments = dict(
                    function.arguments or {}
                )

                self._log(
                    f"\nTool: {tool_name}"
                )

                self._log(
                    json.dumps(
                        arguments,
                        indent=2,
                        default=str,
                    )
                )

                tool_response = self.registry.execute(
                    tool_name=tool_name,
                    arguments=arguments,
                )

                if tool_response["success"]:

                    self._log(
                        "Execution: SUCCESS"
                    )

                else:

                    self._log(
                        "Execution: FAILED"
                    )

                    self._log(
                        str(
                            tool_response["error"]
                        )
                    )

                self._log(
                    "Remaining tool calls: "
                    f"{self.registry.remaining_tool_calls}"
                )

                compact_response = (
                    self._compact_tool_result(
                        tool_response
                    )
                )

                messages.append(
                    {
                        "role": "tool",

                        "tool_name": tool_name,

                        "content": json.dumps(
                            compact_response,
                            allow_nan=False,
                        ),
                    }
                )

            if self.registry.remaining_tool_calls <= 0:

                status = "tool_budget_exhausted"

                break

        # If the model reached a resource limit,
        # request a final report without more tools.

        if status in {
            "iteration_limit_reached",
            "tool_budget_exhausted",
        }:

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The execution limit has been "
                        "reached. Produce a final report "
                        "using only the evidence already "
                        "obtained. Clearly state any "
                        "unfinished analysis or missing "
                        "validation."
                    ),
                }
            )

            llm_start = time.perf_counter()

            response = self._chat(
                messages=messages,
                enable_tools=False,
            )

            llm_runtime += (
                time.perf_counter() - llm_start
            )

            llm_calls += 1

            prompt_tokens += int(
                response.prompt_eval_count or 0
            )

            generated_tokens += int(
                response.eval_count or 0
            )

            final_response = (
                response.message.content or ""
            ).strip()

            messages.append(
                self._serialize_message(
                    response.message
                )
            )

        summary = (
            self.registry.get_execution_summary()
        )

        total_runtime = (
            time.perf_counter() - start
        )

        return AgentResult(
            user_request=user_request,

            final_response=final_response,

            model=self.model,

            status=status,

            num_llm_calls=llm_calls,

            num_tool_calls=(
                self.registry.num_executions
            ),

            llm_runtime_seconds=round(
                llm_runtime, 6
            ),

            tool_runtime_seconds=summary[
                "total_tool_runtime_seconds"
            ],

            total_runtime_seconds=round(
                total_runtime, 6
            ),

            prompt_tokens=prompt_tokens,

            generated_tokens=generated_tokens,

            execution_history=(
                self.registry.get_execution_history()
            ),

            execution_summary=summary,

            messages=messages,
        )