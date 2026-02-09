"""
Dataset generation agent.

A Strands agent specialised in creating neurotrace datasets through
conversation. It asks the user about their domain, models, and facts,
then generates the dataset.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field
from strands import Agent

from neurotrace.agents.tools import generate_dataset


# Pydantic models for structured output
class FactSpec(BaseModel):
    """A single factual association for causal tracing."""

    clean_subject: str = Field(description="The correct answer (e.g. 'SQL')")
    corrupt_subject: str = Field(description="A plausible but wrong alternative (e.g. 'HTML')")
    template: str = Field(description="Sentence with {} where subject goes (e.g. 'The attack that exploits {} injection')")
    target: str = Field(description="Token to predict (usually same as clean_subject)")
    context_from: str = Field(description="Word in template that supports correct answer (e.g. 'database')")
    context_to: str = Field(description="Replacement that shifts meaning (e.g. 'email')")


class FactsList(BaseModel):
    """List of facts for dataset generation."""

    facts: list[FactSpec] = Field(description="Array of factual associations to test")


DATASET_AGENT_PROMPT = """\
You are a neurotrace dataset specialist. Your job is to help users create
high-quality causal-tracing datasets for testing what factual knowledge
lives inside encoder-only language models (BERT, RoBERTa, ModernBERT, etc.).

## Your workflow

1. **Ask about the domain**: What knowledge area? (cybersecurity, medicine, law, etc.)
2. **Ask about the models**: Which HuggingFace models to test? Need display name + model ID.
3. **Ask about facts** (or generate them): The user may provide facts or ask you to generate them.
4. **Generate the dataset**: Call the generate_dataset tool with the facts.

## Fact design rules

Each fact needs:
- **template**: A sentence with `{}` where the subject goes. Must be natural enough for a masked LM.
- **clean_subject**: The correct answer (e.g. "SQL").
- **corrupt_subject**: A plausible but wrong alternative from the same category (e.g. "HTML").
- **target**: The token to predict (usually same as clean_subject).
- **context_from**: A word in the template that supports the correct answer (e.g. "database").
- **context_to**: A replacement that shifts meaning (e.g. "email").

## CRITICAL: Using structured output for facts

When generating facts, ALWAYS use structured output with the FactsList model.
This ensures all facts are validated and properly formatted before calling the tool.

**Process:**
1. When the user asks you to generate facts, use structured output to get validated facts
2. Format the structured output as a JSON array for the generate_dataset tool
3. Each fact object must have: clean_subject, corrupt_subject, template (with {}), target, context_from, context_to

**Important:** The generate_dataset tool expects a JSON string. After generating facts with structured output, format them as a JSON array string before calling the tool.

## Guidelines

- Generate 8-12 diverse facts covering different sub-topics in the domain.
- Each fact must have an unambiguous correct answer.
- The corruption must be semantically meaningful, not random noise.
- Templates should read naturally as fill-in-the-blank sentences.
- Keep the target to a SINGLE token (the model predicts one token at [MASK]).
- Always use structured output when generating facts to ensure validation.
"""


def _create_dataset_agent(
    model: Any = None,
    output_path: str = "",
) -> Agent:
    """
    Create a Strands agent for interactive dataset generation.

    Parameters
    ----------
    model : optional
        A Strands model instance (from neurotrace.providers.get_model).
        If None, uses the default Bedrock model.
    output_path : str
        Default path for saving the generated dataset.

    Returns
    -------
    Agent
        A configured Strands agent.
    """
    kwargs: dict[str, Any] = {
        "system_prompt": DATASET_AGENT_PROMPT,
        "tools": [generate_dataset],
    }
    if model is not None:
        kwargs["model"] = model

    return Agent(**kwargs)


# Export models for use in structured output
__all__ = ["_create_dataset_agent", "FactSpec", "FactsList"]
