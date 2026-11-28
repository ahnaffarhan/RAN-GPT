import json
import time

from dataclasses import asdict, dataclass

from src.agent.ran_agent import RANAgent

from src.agent.evaluation import (
    PlanningRequirements,
    evaluate_agent_run,
)

from src.agent.constrained_registry import (
    ConstrainedToolRegistry,
)

from src.agent.reporting import (
    generate_verified_report,
)


VERIFIED_AGENT_INSTRUCTIONS = """
ADDITIONAL VERIFIED AGENT RULES

The structured AUTHORITATIVE OPERATOR REQUIREMENTS
are the single source of truth for this planning task.

Python enforces these requirements before engineering
execution and independently verifies them afterward.

Do not relax, tighten, invent, or reinterpret any
operator-defined constraint.

Preserve the supplied:
- Timestamp.
- Maximum deployment budget.
- Optimization strategy.
- Minimum traffic satisfaction.
- Minimum user satisfaction.
- Improvement requirement.
- Small-cell association bias.
- Optional congestion constraints.
- Allocation policy, when explicitly specified.

For single-snapshot capacity planning, execute:

1. analyze_congestion
2. optimize_deployment
3. validate_recommendation

Use consistent forecasting, propagation and resource
allocation settings across these tools.

If the allocation policy is unspecified, you may
select an appropriate supported policy. Once selected,
preserve it throughout the session.

ASSOCIATION BIAS

The small_cell_bias_db value is operator-controlled.

Do not choose, optimize, or change this value.
Use the exact value in the structured requirements,
or omit it so the registry inherits the correct value.

CONGESTION CONSTRAINTS

The require_no_overloaded_cells parameter is an
explicit operator constraint.

If it is false, remaining overloaded cells are allowed.
Do not set it to true.

The max_offered_load_percent parameter is also an
explicit operator constraint.

If it is null, no maximum offered-load threshold
has been imposed. Do not invent one.

Minimizing unmet traffic demand is not equivalent
to eliminating all network congestion.

A deployment may improve network performance while
some cells remain overloaded.

VALIDATION

Validate the exact deployment returned by the optimizer.

Use the original operator requirements and established
engineering configuration.

Never introduce additional validation constraints.

Optional arguments already defined by the structured
requirements may be omitted. The registry inherits
their authoritative values.

A successful tool execution does not necessarily mean
that the recommendation has passed validation.

If a tool rejects an unauthorized argument, remove
the conflicting argument or use the required value.

Do not repeat a successful identical tool call.

The external engineering evaluator determines whether
the task is complete.

Do not generate a final numerical engineering report.
The reporting system generates it directly from
verified engineering evidence.

If a tested recommendation fails validation, do not
claim approval or conclude that all possible
deployments are infeasible.
"""


@dataclass
class VerifiedAgentResult:

    user_request: str
    requirements: dict
    model: str
    status: str
    final_response: str

    engineering_evaluation: dict

    num_llm_calls: int
    num_tool_calls: int

    llm_runtime_seconds: float
    tool_runtime_seconds: float
    reporting_runtime_seconds: float
    total_runtime_seconds: float

    prompt_tokens: int
    generated_tokens: int

    early_termination: bool

    execution_history: list[dict]
    execution_summary: dict
    messages: list[dict]

    def to_dict(self) -> dict:

        return asdict(self)


class VerifiedRANAgent(RANAgent):
    """
    Constraint-aware autonomous RAN planning agent.

    Engineering evidence determines completion.
    Authoritative reports are generated without
    additional LLM inference.
    """

    def __init__(
        self,
        requirements: PlanningRequirements,
        model: str = "qwen3:8b",
        host: str = "http://localhost:11434",
        engineering_tools=None,
        max_iterations: int = 12,
        max_tool_calls: int = 20,
        context_window: int = 16384,
        max_output_tokens: int = 2048,
        temperature: float = 0.0,
        verbose: bool = True,
    ):

        self.requirements = requirements

        registry = ConstrainedToolRegistry(
            requirements=requirements,
            engineering_tools=engineering_tools,
            max_tool_calls=max_tool_calls,
        )

        super().__init__(
            model=model,
            host=host,
            registry=registry,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            verbose=verbose,
        )

    def _build_experiment(
        self,
        user_request: str,
        status: str,
        llm_calls: int,
        llm_runtime: float,
        prompt_tokens: int,
        generated_tokens: int,
        start: float,
        messages: list,
    ) -> dict:

        summary = (
            self.registry.get_execution_summary()
        )

        return {
            "user_request": user_request,
            "model": self.model,
            "status": status,

            "num_llm_calls": llm_calls,

            "num_tool_calls":
                self.registry.num_executions,

            "llm_runtime_seconds": llm_runtime,

            "tool_runtime_seconds": summary[
                "total_tool_runtime_seconds"
            ],

            "total_runtime_seconds":
                time.perf_counter() - start,

            "prompt_tokens": prompt_tokens,

            "generated_tokens": generated_tokens,

            "execution_history":
                self.registry.get_execution_history(),

            "execution_summary": summary,

            "messages": messages,
        }

    def _check_engineering_completion(
        self,
        experiment: dict,
    ) -> dict | None:

        required_tools = {
            "analyze_congestion",
            "optimize_deployment",
            "validate_recommendation",
        }

        successful_tools = {
            record["tool_name"]
            for record in experiment[
                "execution_history"
            ]
            if record["success"]
        }

        if not required_tools.issubset(
            successful_tools
        ):

            return None

        # The existing evaluator expects completed
        # conversation status. Evaluate a prospective
        # completion without modifying the live state.

        candidate = dict(experiment)

        candidate["status"] = "completed"

        try:

            return evaluate_agent_run(
                candidate,
                self.requirements,
            )

        except (KeyError, TypeError, ValueError):

            # Incomplete or incompatible engineering
            # evidence must not authorize completion.

            return None

    def run(
        self,
        user_request: str,
    ) -> VerifiedAgentResult:

        from src.agent.prompts import SYSTEM_PROMPT

        if (
            not isinstance(user_request, str)
            or not user_request.strip()
        ):

            raise ValueError(
                "A non-empty operator request "
                "is required."
            )

        start = time.perf_counter()

        self.registry.reset_execution_history()

        requirements_json = json.dumps(
            asdict(self.requirements),
            indent=2,
        )

        system_prompt = (
            SYSTEM_PROMPT
            + "\n"
            + VERIFIED_AGENT_INSTRUCTIONS
            + "\nAUTHORITATIVE OPERATOR REQUIREMENTS:\n"
            + requirements_json
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt,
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

        early_termination = False

        consecutive_no_progress = 0

        maximum_no_progress = 2

        status = "iteration_limit_reached"

        self._log("\n" + "=" * 65)
        self._log("RAN-GPT VERIFIED AUTONOMOUS AGENT")
        self._log("=" * 65)

        self._log(f"Model: {self.model}")

        self._log(
            f"\nOperator requirements:\n"
            f"{requirements_json}"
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

            try:

                response = self._chat(
                    messages=messages,
                    enable_tools=True,
                )

            except Exception as error:

                llm_runtime += (
                    time.perf_counter() - llm_start
                )

                llm_calls += 1

                status = "llm_error"

                self._log(
                    f"LLM error: {error}"
                )

                break

            elapsed = (
                time.perf_counter() - llm_start
            )

            llm_runtime += elapsed
            llm_calls += 1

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

            if not tool_calls:

                # The LLM attempted to finish before
                # sufficient evidence was collected.

                messages.append({
                    "role": "user",
                    "content": (
                        "Engineering verification is "
                        "not yet complete. Continue "
                        "using the required engineering "
                        "tools. Preserve the original "
                        "operator requirements."
                    ),
                })

                self._log(
                    "Premature completion prevented."
                )

                continue
            executions_before = self.registry.num_executions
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
                        "Execution: REJECTED"
                    )

                    self._log(
                        str(tool_response["error"])
                    )

                compact_response = (
                    self._compact_tool_result(
                        tool_response
                    )
                )

                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": json.dumps(
                        compact_response,
                        allow_nan=False,
                    ),
                })

            # Check engineering evidence after
            # every complete batch of tool calls.

            experiment = self._build_experiment(
                user_request=user_request,
                status=status,
                llm_calls=llm_calls,
                llm_runtime=llm_runtime,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                start=start,
                messages=messages,
            )

            evaluation = (
                self._check_engineering_completion(
                    experiment
                )
            )

            if (
                evaluation is not None
                and evaluation[
                    "engineering_task_success"
                ]
            ):

                status = "completed"

                early_termination = True

                self._log(
                    "\nENGINEERING VERIFICATION PASSED"
                )

                self._log(
                    f"Checks: "
                    f"{evaluation['passed_checks']}/"
                    f"{evaluation['num_checks']}"
                )

                self._log(
                    "Terminating LLM inference early."
                )

                break

            if evaluation is not None:

                failed = evaluation[
                    "failed_criteria"
                ]

                messages.append({
                    "role": "user",
                    "content": (
                        "Engineering verification "
                        "has not passed. Failed checks: "
                        + json.dumps(failed)
                        + ". Correct the engineering "
                        "workflow without relaxing "
                        "operator constraints."
                    ),
                })
            # Detect repeated batches that produce no new
            # engineering executions.

            if self.registry.num_executions == executions_before:

                consecutive_no_progress += 1

                self._log(
                    f"No-progress iterations: "
                    f"{consecutive_no_progress}"
                )

            else:

                consecutive_no_progress = 0

            if consecutive_no_progress >= maximum_no_progress:

                status = "repeated_tool_loop"

                self._log(
                    "Stopping repeated tool execution loop."
                )

                break

            if self.registry.remaining_tool_calls <= 0:

                status = "tool_budget_exhausted"

                break

        # Build the final structured experiment.

        experiment = self._build_experiment(
            user_request=user_request,
            status=status,
            llm_calls=llm_calls,
            llm_runtime=llm_runtime,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            start=start,
            messages=messages,
        )

        reporting_start = time.perf_counter()

        try:

            evaluation = evaluate_agent_run(
                experiment,
                self.requirements,
            )

            final_response = generate_verified_report(
                experiment,
                self.requirements,
            )

        except (KeyError, TypeError, ValueError) as error:

            status = "verification_incomplete"

            early_termination = False

            evaluation = {
                "engineering_task_success": False,
                "failed_criteria": [
                    "incomplete_engineering_evidence"
                ],
                "error": str(error),
            }

            final_response = (
                "# RAN-GPT Engineering Report\n\n"
                "**Status: NOT VERIFIED**\n\n"
                "Insufficient consistent engineering "
                "evidence was collected. No approved "
                "deployment recommendation can be "
                "issued."
            )

        reporting_runtime = (
            time.perf_counter() - reporting_start
        )

        total_runtime = (
            time.perf_counter() - start
        )

        return VerifiedAgentResult(
            user_request=user_request,

            requirements=asdict(
                self.requirements
            ),

            model=self.model,

            status=status,

            final_response=final_response,

            engineering_evaluation=evaluation,

            num_llm_calls=llm_calls,

            num_tool_calls=experiment[
                "num_tool_calls"
            ],

            llm_runtime_seconds=round(
                llm_runtime, 6
            ),

            tool_runtime_seconds=experiment[
                "tool_runtime_seconds"
            ],

            reporting_runtime_seconds=round(
                reporting_runtime, 6
            ),

            total_runtime_seconds=round(
                total_runtime, 6
            ),

            prompt_tokens=prompt_tokens,

            generated_tokens=generated_tokens,

            early_termination=early_termination,

            execution_history=experiment[
                "execution_history"
            ],

            execution_summary=experiment[
                "execution_summary"
            ],

            messages=messages,
        )