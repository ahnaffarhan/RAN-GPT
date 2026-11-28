"""
Small-cell deployment search space for RAN-GPT.

Defines valid deployment configurations and
enumerates candidates under an infrastructure budget.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb


@dataclass(frozen=True)
class DeploymentScenario:

    small_cell_ids: tuple[str, ...]

    def __post_init__(self):

        if len(set(self.small_cell_ids)) != len(
            self.small_cell_ids
        ):
            raise ValueError(
                "Duplicate small-cell IDs."
            )

    @property
    def num_deployments(self):

        return len(self.small_cell_ids)

    @property
    def scenario_id(self):

        if not self.small_cell_ids:
            return "baseline"

        return "+".join(self.small_cell_ids)


def validate_candidate_ids(candidate_ids):

    candidate_ids = tuple(candidate_ids)

    if len(set(candidate_ids)) != len(candidate_ids):

        raise ValueError(
            "Duplicate candidate IDs."
        )

    for station_id in candidate_ids:

        if not isinstance(station_id, str):

            raise TypeError(
                "Candidate IDs must be strings."
            )

        if not station_id:

            raise ValueError(
                "Empty candidate ID."
            )

    return candidate_ids


def count_deployment_scenarios(
    num_candidates,
    max_deployments,
    include_baseline=True
):

    if num_candidates < 0:

        raise ValueError(
            "Number of candidates cannot be negative."
        )

    if max_deployments < 0:

        raise ValueError(
            "Deployment budget cannot be negative."
        )

    if max_deployments > num_candidates:

        raise ValueError(
            "Budget exceeds available candidates."
        )

    start = 0 if include_baseline else 1

    return sum(
        comb(num_candidates, k)
        for k in range(
            start,
            max_deployments + 1
        )
    )


def enumerate_deployment_scenarios(
    candidate_ids,
    max_deployments,
    include_baseline=True
):

    candidate_ids = validate_candidate_ids(
        candidate_ids
    )

    expected_count = count_deployment_scenarios(
        num_candidates=len(candidate_ids),
        max_deployments=max_deployments,
        include_baseline=include_baseline
    )

    scenarios = []

    start = 0 if include_baseline else 1

    for k in range(
        start,
        max_deployments + 1
    ):

        for selected_ids in combinations(
            candidate_ids,
            k
        ):

            scenario = DeploymentScenario(
                small_cell_ids=selected_ids
            )

            scenarios.append(scenario)

    if len(scenarios) != expected_count:

        raise RuntimeError(
            "Unexpected deployment scenario count."
        )

    return scenarios