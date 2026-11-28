from datetime import datetime

from src.agent.evaluation import PlanningRequirements
from src.agent.tool_registry import ToolRegistry


class ConstrainedToolRegistry(ToolRegistry):
    """
    Constraint-aware and stateful engineering tool registry.

    Preserves operator requirements and maintains consistent
    simulation settings throughout a planning session.
    """

    SHARED_SETTINGS = (
        "forecasting_model",
        "propagation_model",
        "allocation_policy",
    )

    CONFIGURATION_TOOLS = {
        "analyze_congestion",
        "simulate_deployment",
        "optimize_deployment",
        "validate_recommendation",
    }

    def __init__(
        self,
        requirements: PlanningRequirements,
        engineering_tools=None,
        max_tool_calls: int = 20,
    ):

        super().__init__(
            engineering_tools=engineering_tools,
            max_tool_calls=max_tool_calls,
        )

        self.requirements = requirements

        self.locked_configuration = {}

        self.locked_bias = None

    @staticmethod
    def require_equal(
        field: str,
        actual,
        expected,
    ) -> None:

        if actual != expected:

            raise ValueError(
                f"Operator constraint violation: "
                f"'{field}' must be {expected!r}, "
                f"but received {actual!r}."
            )

    def reset_execution_history(self):

        super().reset_execution_history()

        self.locked_configuration = {}

        self.locked_bias = None

    def get_locked_configuration(self) -> dict:

        configuration = dict(
            self.locked_configuration
        )

        if self.locked_bias is not None:

            configuration[
                "small_cell_bias_db"
            ] = self.locked_bias

        return configuration

    def prepare_arguments(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:

        """
        Inherit omitted settings from the established
        engineering configuration.

        Explicit conflicting settings are not silently
        overwritten. They are rejected during validation.
        """

        prepared = dict(arguments)

        if tool_name in self.CONFIGURATION_TOOLS:

            for field, value in (
                self.locked_configuration.items()
            ):

                prepared.setdefault(
                    field,
                    value,
                )

            if (
                self.requirements.allocation_policy
                is not None
            ):

                prepared.setdefault(
                    "allocation_policy",
                    self.requirements.allocation_policy,
                )

                if tool_name in {
                    "simulate_deployment",
                    "optimize_deployment",
                    "validate_recommendation",
                }:

                    prepared.setdefault(
                        "small_cell_bias_db",
                        self.requirements.small_cell_bias_db,
                    )

                if tool_name == "validate_recommendation":

                    prepared.setdefault(
                        "require_no_overloaded_cells",
                        self.requirements.require_no_overloaded_cells,
                    )

                    prepared.setdefault(
                        "max_offered_load_percent",
                        self.requirements.max_offered_load_percent,
                    )

        return prepared

    def validate_arguments(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:

        prepared = self.prepare_arguments(
            tool_name,
            arguments,
        )

        validated = super().validate_arguments(
            tool_name=tool_name,
            arguments=prepared,
        )

        requirements = self.requirements

        # Preserve task scope.

        if tool_name == "optimize_robust_deployment":

            raise ValueError(
                "Robust optimization is outside "
                "the current single-snapshot task."
            )

        # Preserve timestamp.

        if "timestamp" in validated:

            actual_time = datetime.fromisoformat(
                validated["timestamp"]
            )

            expected_time = datetime.fromisoformat(
                requirements.timestamp
            )

            self.require_equal(
                "timestamp",
                actual_time,
                expected_time,
            )

        # Preserve infrastructure budget.

        if "max_deployments" in validated:

            self.require_equal(
                "max_deployments",
                validated["max_deployments"],
                requirements.max_deployments,
            )

        if "small_cell_ids" in validated:

            sites = validated["small_cell_ids"]

            if len(sites) > requirements.max_deployments:

                raise ValueError(
                    "Proposed deployment exceeds "
                    "the operator's deployment budget."
                )

            if len(sites) != len(set(sites)):

                raise ValueError(
                    "Duplicate small-cell IDs "
                    "are not permitted."
                )

        # Preserve search strategy.

        if tool_name == "optimize_deployment":

            self.require_equal(
                "strategy",
                validated["strategy"],
                requirements.strategy,
            )

        # Preserve explicitly requested allocation policy.

        if (
            requirements.allocation_policy is not None
            and "allocation_policy" in validated
        ):

            self.require_equal(
                "allocation_policy",
                validated["allocation_policy"],
                requirements.allocation_policy,
            )

        # Preserve established engineering configuration.

        if tool_name in self.CONFIGURATION_TOOLS:

            for field, expected in (
                self.locked_configuration.items()
            ):

                if field in validated:

                    actual = validated[field]

                    if actual != expected:

                        raise ValueError(
                            f"Engineering configuration "
                            f"conflict: '{field}' is "
                            f"locked to {expected!r}, "
                            f"but received {actual!r}. "
                            f"Use the established "
                            f"configuration."
                        )

        # Preserve association bias.

        # Preserve operator-defined association bias.

        if "small_cell_bias_db" in validated:

            self.require_equal(
                "small_cell_bias_db",
                validated["small_cell_bias_db"],
                requirements.small_cell_bias_db,
            )

            if self.locked_bias is not None:

                self.require_equal(
                    "locked_small_cell_bias_db",
                    validated["small_cell_bias_db"],
                    self.locked_bias,
                )

        # Preserve performance constraints.

         # Preserve performance constraints.

        if tool_name == "validate_recommendation":

            self.require_equal(
                "min_traffic_satisfaction_percent",
                validated[
                    "min_traffic_satisfaction_percent"
                ],
                requirements.min_traffic_satisfaction_percent,
            )

            self.require_equal(
                "min_user_satisfaction_percent",
                validated[
                    "min_user_satisfaction_percent"
                ],
                requirements.min_user_satisfaction_percent,
            )

            self.require_equal(
                "require_improvement",
                validated["require_improvement"],
                requirements.require_improvement,
            )

            self.require_equal(
                "require_no_overloaded_cells",
                validated["require_no_overloaded_cells"],
                requirements.require_no_overloaded_cells,
            )

            self.require_equal(
                "max_offered_load_percent",
                validated["max_offered_load_percent"],
                requirements.max_offered_load_percent,
            )

        return validated

    def execute(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:

        # Prepare effective arguments before calling
        # the parent registry so inherited settings
        # are included in the execution trace.

        if isinstance(arguments, dict):

            prepared = self.prepare_arguments(
                tool_name,
                arguments,
            )

        else:

            prepared = arguments

        response = super().execute(
            tool_name=tool_name,
            arguments=prepared,
        )

        if not response["success"]:

            return response

        result = response["result"]

        # Lock settings only after successful
        # engineering execution.

        if tool_name in self.CONFIGURATION_TOOLS:

            for field in self.SHARED_SETTINGS:

                if field in result:

                    self.locked_configuration.setdefault(
                        field,
                        result[field],
                    )

        # Lock association bias after the first
        # successful deployment-related operation.

        if tool_name in {
            "simulate_deployment",
            "optimize_deployment",
            "validate_recommendation",
        }:

            if self.locked_bias is None:

                self.locked_bias = result.get(
                    "small_cell_bias_db",
                    prepared.get(
                        "small_cell_bias_db",
                        0.0,
                    ),
                )

        return response