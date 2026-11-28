import pytest

from src.agent.evaluation import PlanningRequirements
from src.agent.constrained_registry import (
    ConstrainedToolRegistry,
)


TIMESTAMP = "2026-11-23T18:00:00"


@pytest.fixture(scope="module")
def registry():

    requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        max_deployments=3,
        strategy="greedy",
        allocation_policy="max_throughput",
        small_cell_bias_db=0.0,
        require_no_overloaded_cells=False,
        max_offered_load_percent=None,
    )

    return ConstrainedToolRegistry(
        requirements=requirements,
    )


def optimization_arguments():

    return {
        "timestamp": TIMESTAMP,
        "max_deployments": 3,
        "strategy": "greedy",
    }


def validation_arguments():

    return {
        "timestamp": TIMESTAMP,
        "small_cell_ids": ["S1", "S6", "S9"],
        "max_deployments": 3,
        "min_traffic_satisfaction_percent": 50.0,
        "min_user_satisfaction_percent": 10.0,
        "require_improvement": True,
    }


def test_default_association_bias_inheritance(registry):

    arguments = registry.validate_arguments(
        "optimize_deployment",
        optimization_arguments(),
    )

    assert arguments["small_cell_bias_db"] == 0.0


def test_unauthorized_association_bias(registry):

    arguments = optimization_arguments()
    arguments["small_cell_bias_db"] = 3.0

    with pytest.raises(
        ValueError,
        match="small_cell_bias_db",
    ):

        registry.validate_arguments(
            "optimize_deployment",
            arguments,
        )


def test_unauthorized_validation_bias(registry):

    arguments = validation_arguments()
    arguments["small_cell_bias_db"] = 3.0

    with pytest.raises(
        ValueError,
        match="small_cell_bias_db",
    ):

        registry.validate_arguments(
            "validate_recommendation",
            arguments,
        )


def test_unauthorized_no_overload_constraint(registry):

    arguments = validation_arguments()
    arguments["require_no_overloaded_cells"] = True

    with pytest.raises(
        ValueError,
        match="require_no_overloaded_cells",
    ):

        registry.validate_arguments(
            "validate_recommendation",
            arguments,
        )


def test_unauthorized_maximum_load_constraint(registry):

    arguments = validation_arguments()
    arguments["max_offered_load_percent"] = 100.0

    with pytest.raises(
        ValueError,
        match="max_offered_load_percent",
    ):

        registry.validate_arguments(
            "validate_recommendation",
            arguments,
        )


def test_optional_constraint_inheritance(registry):

    arguments = registry.validate_arguments(
        "validate_recommendation",
        validation_arguments(),
    )

    assert arguments["small_cell_bias_db"] == 0.0

    assert (
        arguments["require_no_overloaded_cells"]
        is False
    )

    assert (
        arguments["max_offered_load_percent"]
        is None
    )


def test_authorized_nondefault_constraints(registry):

    requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        allocation_policy="max_throughput",
        small_cell_bias_db=3.0,
        require_no_overloaded_cells=True,
        max_offered_load_percent=100.0,
    )

    custom_registry = ConstrainedToolRegistry(
        requirements=requirements,
        engineering_tools=registry.engineering_tools,
    )

    arguments = custom_registry.validate_arguments(
        "validate_recommendation",
        validation_arguments(),
    )

    assert arguments["small_cell_bias_db"] == 3.0

    assert (
        arguments["require_no_overloaded_cells"]
        is True
    )

    assert (
        arguments["max_offered_load_percent"]
        == 100.0
    )


def test_authorized_constraint_cannot_be_relaxed(registry):

    requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        require_no_overloaded_cells=True,
    )

    custom_registry = ConstrainedToolRegistry(
        requirements=requirements,
        engineering_tools=registry.engineering_tools,
    )

    arguments = validation_arguments()
    arguments["require_no_overloaded_cells"] = False

    with pytest.raises(
        ValueError,
        match="require_no_overloaded_cells",
    ):

        custom_registry.validate_arguments(
            "validate_recommendation",
            arguments,
        )