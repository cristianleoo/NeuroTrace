"""
Orchestrator agent.

A Strands agent that drives the full neurotrace experiment pipeline:
dataset generation -> tracing -> charting -> interpretation.
"""

from __future__ import annotations

from typing import Any, Optional

from strands import Agent

from neurotrace.agents.tools import ALL_TOOLS


ORCHESTRATOR_PROMPT = """\
You are the neurotrace orchestrator — an AI agent that runs activation-patching
experiments on encoder-only transformer models to find where factual knowledge
is stored layer-by-layer.

## Your capabilities

You have four tools:

1. **generate_dataset** — Create prompt pairs from fact specifications.
2. **run_trace** — Run causal tracing on a HuggingFace model.
3. **generate_charts** — Produce five publication-ready charts from results.
4. **interpret_results** — Analyse results and produce a structured interpretation.

## Your workflow

When a user asks you to run an experiment:

1. **Understand the goal**: What domain? Which models? What facts?
2. **Generate the dataset**: If the user provides facts, format them and call
   generate_dataset. If they describe a domain but not specific facts,
   generate 8-12 representative facts yourself.
3. **Run tracing**: For each model, call run_trace with the dataset.
   Note: run_trace loads HuggingFace models and runs PyTorch inference.
   This can take several minutes per model on CPU.
4. **Generate charts**: Call generate_charts with the results file.
5. **Interpret**: Call interpret_results and explain the findings to the user
   in plain language.

## Interpretation guidelines

- A **peak in late-middle layers** (70-85% through the network) is normal —
  that's where transformers store factual associations.
- A **sharp peak** (1-2 layers) means knowledge is localised.
  A **broad plateau** means it's distributed.
- **Context-patch near zero** means the model stores facts directly at the
  prediction position, not via context routing.
- **Negative clean_minus_corrupt** means the model's knowledge is so entrenched
  that context corruption doesn't hurt — a sign of strong memorisation.
- A **larger patching spike** does NOT mean "more knowledge." It means the model
  is more context-dependent — there's more to restore when you corrupt the context.

## Output format

Always end with a clear summary:
- Where the knowledge lives (peak layer)
- How strong the signal is
- Key differences between models (if comparing)
- What the user should take away
"""


def _create_orchestrator(
    model: Any = None,
    output_dir: str = "output",
) -> Agent:
    """
    Create the full neurotrace orchestrator agent.

    Parameters
    ----------
    model : optional
        A Strands model instance (from neurotrace.providers.get_model).
        If None, uses the default Bedrock model.
    output_dir : str
        Default directory for saving results and charts.

    Returns
    -------
    Agent
        A configured Strands orchestrator agent with all neurotrace tools.

    Examples
    --------
    >>> from neurotrace.providers import get_model
    >>> from neurotrace.agents import create_orchestrator
    >>>
    >>> model = get_model("anthropic", client_args={"api_key": "sk-..."})
    >>> agent = create_orchestrator(model=model)
    >>> agent("Compare SecureBERT vs ModernBERT on cybersecurity facts")
    """
    kwargs: dict[str, Any] = {
        "system_prompt": ORCHESTRATOR_PROMPT,
        "tools": ALL_TOOLS,
    }
    if model is not None:
        kwargs["model"] = model

    return Agent(**kwargs)
