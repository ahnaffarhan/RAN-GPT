from src.agent.verified_agent import (
    VerifiedRANAgent,
)

from src.agent.efficient_registry import (
    EfficientToolRegistry,
)

from src.agent.compact_evidence import (
    compact_engineering_response,
)


class EfficientVerifiedRANAgent(VerifiedRANAgent):
    """
    Verified autonomous agent with:

    - Stateful engineering configuration.
    - Session-level result caching.
    - Compact engineering evidence.
    - Bounded LLM execution.
    """

    def __init__(
        self,
        requirements,
        model="qwen3:8b",
        host="http://localhost:11434",
        engineering_tools=None,
        max_iterations=6,
        max_tool_calls=12,
        context_window=8192,
        max_output_tokens=512,
        temperature=0.0,
        verbose=True,
    ):

        super().__init__(
            requirements=requirements,
            model=model,
            host=host,
            engineering_tools=engineering_tools,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            verbose=verbose,
        )

        self.registry = EfficientToolRegistry(
            requirements=requirements,
            engineering_tools=(
                self.registry.engineering_tools
            ),
            max_tool_calls=max_tool_calls,
        )

    def _compact_tool_result(
        self,
        response,
    ):

        return compact_engineering_response(
            response
        )

    def get_efficiency_statistics(self):

        return self.registry.get_cache_statistics()