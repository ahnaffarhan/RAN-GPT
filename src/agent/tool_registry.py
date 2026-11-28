import inspect
import json
import time

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, get_type_hints

from pydantic import TypeAdapter, ValidationError

from src.agent.validation_tools import (
    ValidatedEngineeringTools,
)


@dataclass
class ToolExecutionRecord:
    """
    Auditable record of one tool execution.
    """

    execution_id: int
    timestamp: str
    tool_name: str
    arguments: dict
    success: bool
    runtime_seconds: float
    result: dict | None
    error: str | None

    def to_dict(self) -> dict:

        return {
            "execution_id": self.execution_id,
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "success": self.success,
            "runtime_seconds": self.runtime_seconds,
            "result": self.result,
            "error": self.error,
        }


class ToolRegistry:
    """
    Controlled execution interface between
    the LLM and RAN engineering functions.
    """

    def __init__(
        self,
        engineering_tools: (
            ValidatedEngineeringTools | None
        ) = None,
        max_tool_calls: int = 20,
    ):

        if (
            isinstance(max_tool_calls, bool)
            or not isinstance(max_tool_calls, int)
            or max_tool_calls <= 0
        ):
            raise ValueError(
                "max_tool_calls must be a positive integer."
            )

        self.engineering_tools = (
            engineering_tools
            if engineering_tools is not None
            else ValidatedEngineeringTools()
        )

        self.max_tool_calls = max_tool_calls

        self.execution_history = []

        # Explicit function allowlist.

        self._tools = {
            "get_network_overview":
                self.engineering_tools.get_network_overview,

            "forecast_traffic":
                self.engineering_tools.forecast_traffic,

            "analyze_congestion":
                self.engineering_tools.analyze_congestion,

            "simulate_deployment":
                self.engineering_tools.simulate_deployment,

            "optimize_deployment":
                self.engineering_tools.optimize_deployment,

            "optimize_robust_deployment":
                self.engineering_tools.optimize_robust_deployment,

            "validate_recommendation":
                self.engineering_tools.validate_recommendation,
        }

    @property
    def tool_names(self) -> list[str]:

        return list(self._tools.keys())

    @property
    def num_tools(self) -> int:

        return len(self._tools)

    @property
    def num_executions(self) -> int:

        return len(self.execution_history)

    @property
    def remaining_tool_calls(self) -> int:

        return max(
            0,
            self.max_tool_calls - self.num_executions,
        )

    def get_callable_tools(self) -> list:

        """
        Return registered Python functions for
        Ollama's native function-calling interface.
        """

        return list(self._tools.values())

    def describe_tools(self) -> list[dict]:

        """
        Return descriptions and signatures of
        all permitted engineering functions.
        """

        descriptions = []

        for name, function in self._tools.items():

            descriptions.append(
                {
                    "name": name,
                    "signature": str(
                        inspect.signature(function)
                    ),
                    "description": (
                        inspect.getdoc(function) or ""
                    ),
                }
            )

        return descriptions

    def validate_arguments(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:

        """
        Validate function name, argument names,
        required parameters and Python data types.
        """

        if tool_name not in self._tools:

            raise ValueError(
                f"Tool '{tool_name}' is not registered."
            )

        if not isinstance(arguments, dict):

            raise ValueError(
                "Tool arguments must be a dictionary."
            )

        function = self._tools[tool_name]

        signature = inspect.signature(function)

        type_hints = get_type_hints(function)

        try:

            bound = signature.bind(**arguments)

        except TypeError as error:

            raise ValueError(
                f"Invalid tool arguments: {error}"
            ) from error

        # Include default parameter values.

        bound.apply_defaults()

        validated = {}

        for name, value in bound.arguments.items():

            annotation = type_hints.get(name, Any)

            try:

                adapter = TypeAdapter(annotation)

                validated[name] = (
                    adapter.validate_python(
                        value,
                        strict=True,
                    )
                )

            except ValidationError as error:

                raise ValueError(
                    f"Invalid argument '{name}': "
                    f"{error}"
                ) from error

        return validated

    def execute(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:

        """
        Execute a registered tool and return
        a structured success or failure response.
        """

        if self.remaining_tool_calls <= 0:

            return {
                "success": False,
                "tool_name": tool_name,
                "result": None,
                "error": (
                    "Tool execution budget exhausted."
                ),
                "remaining_tool_calls": 0,
            }

        start = time.perf_counter()

        execution_id = self.num_executions + 1

        execution_timestamp = (
            datetime.now(timezone.utc).isoformat()
        )

        result = None
        error_message = None
        success = False

        recorded_arguments = (
            arguments.copy()
            if isinstance(arguments, dict)
            else {
                "invalid_arguments": repr(arguments)
            }
        )

        try:

            validated_arguments = (
                self.validate_arguments(
                    tool_name=tool_name,
                    arguments=arguments,
                )
            )

            function = self._tools[tool_name]

            result = function(
                **validated_arguments
            )

            if not isinstance(result, dict):

                raise TypeError(
                    "Engineering tools must return "
                    "a dictionary."
                )

            # Reject NaN, infinity and unsupported
            # objects before returning to the LLM.

            json.dumps(
                result,
                allow_nan=False,
            )

            success = True

        except Exception as error:

            result = None

            error_message = (
                f"{type(error).__name__}: {error}"
            )

        runtime = time.perf_counter() - start

        record = ToolExecutionRecord(
            execution_id=execution_id,
            timestamp=execution_timestamp,
            tool_name=tool_name,
            arguments=recorded_arguments,
            success=success,
            runtime_seconds=round(runtime, 6),
            result=result,
            error=error_message,
        )

        self.execution_history.append(record)

        return {
            "execution_id": execution_id,
            "tool_name": tool_name,
            "success": success,
            "result": result,
            "error": error_message,
            "runtime_seconds": round(runtime, 6),
            "remaining_tool_calls": (
                self.remaining_tool_calls
            ),
        }

    def get_execution_history(
        self,
        include_results: bool = True,
    ) -> list[dict]:

        """
        Return an auditable tool execution trace.
        """

        history = []

        for record in self.execution_history:

            item = record.to_dict()

            if not include_results:

                item.pop("result", None)

            history.append(item)

        return history

    def get_execution_summary(self) -> dict:

        """
        Summarize tool usage and execution costs.
        """

        successful = sum(
            record.success
            for record in self.execution_history
        )

        failed = self.num_executions - successful

        tool_counts = {}

        for record in self.execution_history:

            name = record.tool_name

            tool_counts[name] = (
                tool_counts.get(name, 0) + 1
            )

        return {
            "registered_tools": self.num_tools,
            "maximum_tool_calls": self.max_tool_calls,
            "total_executions": self.num_executions,
            "successful_executions": successful,
            "failed_executions": failed,
            "remaining_tool_calls": (
                self.remaining_tool_calls
            ),
            "total_tool_runtime_seconds": round(
                sum(
                    record.runtime_seconds
                    for record in self.execution_history
                ),
                6,
            ),
            "tool_usage_counts": tool_counts,
        }

    def reset_execution_history(self) -> None:

        """
        Start a fresh execution session.
        """

        self.execution_history.clear()