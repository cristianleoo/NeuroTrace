"""
Strands-based agents for neurotrace.

Provides:
    - tools: Strands @tool functions wrapping neurotrace core
    - orchestrator: A full experiment agent that drives the pipeline
    - dataset_agent: An agent that generates datasets through conversation
    - FactSpec, FactsList: Pydantic models for structured output

Requires: pip install 'neurotrace[agents]'
"""

from __future__ import annotations


def _check_strands():
    try:
        import strands  # noqa: F401
    except ImportError:
        raise ImportError(
            "neurotrace.agents requires strands-agents. "
            "Install with: pip install 'neurotrace[agents]'"
        ) from None


def create_orchestrator(model=None, output_dir: str = "output"):
    """Create the full neurotrace orchestrator agent."""
    _check_strands()
    from neurotrace.agents.orchestrator import _create_orchestrator
    return _create_orchestrator(model=model, output_dir=output_dir)


def create_dataset_agent(model=None, output_path: str = ""):
    """Create an interactive dataset generation agent."""
    _check_strands()
    from neurotrace.agents.dataset_agent import _create_dataset_agent
    return _create_dataset_agent(model=model, output_path=output_path)


# Export Pydantic models for structured output
def _get_fact_models():
    """Get Pydantic models for structured fact generation."""
    _check_strands()
    from neurotrace.agents.dataset_agent import FactSpec, FactsList
    return FactSpec, FactsList


__all__ = ["create_orchestrator", "create_dataset_agent", "_get_fact_models"]
