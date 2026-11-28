import json

from copy import deepcopy

from src.agent.constrained_registry import (
    ConstrainedToolRegistry,
)


class EfficientToolRegistry(ConstrainedToolRegistry):
    """
    Stateful engineering registry with duplicate-call
    detection and session-level result caching.
    """

    def __init__(
        self,
        requirements,
        engineering_tools=None,
        max_tool_calls=20,
    ):

        super().__init__(
            requirements=requirements,
            engineering_tools=engineering_tools,
            max_tool_calls=max_tool_calls,
        )

        self._result_cache = {}

        self.cache_hits = 0

        self.cache_misses = 0

    def reset_execution_history(self):

        super().reset_execution_history()

        self._result_cache = {}

        self.cache_hits = 0

        self.cache_misses = 0

    def _build_cache_key(
        self,
        tool_name,
        arguments,
    ):

        # Resolve inherited configuration and
        # default arguments before comparison.

        validated = self.validate_arguments(
            tool_name,
            arguments,
        )

        normalized = deepcopy(validated)

        # Deployment order does not change
        # the selected infrastructure.

        if "small_cell_ids" in normalized:

            normalized["small_cell_ids"] = sorted(
                normalized["small_cell_ids"]
            )

        if "timestamp" in normalized:

            from datetime import datetime

            normalized["timestamp"] = (
                datetime.fromisoformat(
                    normalized["timestamp"]
                ).isoformat()
            )

        return json.dumps(
            {
                "tool_name": tool_name,
                "arguments": normalized,
            },
            sort_keys=True,
            allow_nan=False,
        )

    def execute(
        self,
        tool_name,
        arguments,
    ):

        if self.remaining_tool_calls <= 0:

            return super().execute(
                tool_name,
                arguments,
            )

        try:

            cache_key = self._build_cache_key(
                tool_name,
                arguments,
            )

        except Exception:

            # Let the parent registry handle
            # invalid arguments and log the failure.

            return super().execute(
                tool_name,
                arguments,
            )

        if cache_key in self._result_cache:

            self.cache_hits += 1

            cached = deepcopy(
                self._result_cache[cache_key]
            )

            cached["cache_hit"] = True

            cached["duplicate_call"] = True

            cached["runtime_seconds"] = 0.0

            cached["remaining_tool_calls"] = (
                self.remaining_tool_calls
            )

            cached["message"] = (
                "Identical engineering evidence "
                "already exists. No new simulation "
                "was performed. Proceed to the next "
                "required engineering stage."
            )

            return cached

        self.cache_misses += 1

        response = super().execute(
            tool_name,
            arguments,
        )

        response["cache_hit"] = False

        response["duplicate_call"] = False

        if response["success"]:

            self._result_cache[cache_key] = (
                deepcopy(response)
            )

        return response

    def get_cache_statistics(self):

        total = (
            self.cache_hits
            + self.cache_misses
        )

        return {
            "cache_hits": self.cache_hits,

            "cache_misses": self.cache_misses,

            "cached_results": len(
                self._result_cache
            ),

            "avoided_tool_executions":
                self.cache_hits,

            "cache_hit_rate_percent": (
                round(
                    self.cache_hits / total * 100,
                    4,
                )
                if total > 0
                else 0.0
            ),
        }