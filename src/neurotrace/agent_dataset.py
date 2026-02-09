"""
Agent-friendly dataset generation for neurotrace.

This module provides a structured schema and builder that AI agents (Claude
Code, Cursor, OpenClaw, etc.) can use to generate causal-tracing datasets
through a question-driven flow.

Instead of asking users to hand-craft fact tuples, an agent can:
    1. Ask the user what domain / models / analysis they want.
    2. Fill in a DatasetSpec with the answers.
    3. Call generate_from_spec() to produce the full dataset.

The module also exposes JSON-serialisable schemas so agents can validate
their own output before passing it to neurotrace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from neurotrace.dataset import build_dataset


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class FactSpec:
    """A single factual association to test.

    Attributes
    ----------
    clean_subject : str
        The correct subject/answer that completes the template (e.g. "SQL").
    corrupt_subject : str
        A plausible but incorrect alternative (e.g. "HTML").
    template : str
        A sentence with ``{}`` where the subject goes. Must contain enough
        context for the model to predict the target at ``[MASK]``.
        Example: "The attack that exploits input sanitization failures in a
        database is known as {} injection"
    target : str
        The token the model should predict (usually same as clean_subject).
    context_from : str
        A context word in the template that anchors the fact (e.g. "database").
    context_to : str
        A replacement for context_from that shifts meaning (e.g. "email").
    """

    clean_subject: str
    corrupt_subject: str
    template: str
    target: str
    context_from: str
    context_to: str


@dataclass
class ModelSpec:
    """A model to trace.

    Attributes
    ----------
    name : str
        Display name (e.g. "SecureBERT").
    huggingface_id : str
        HuggingFace model identifier (e.g. "cisco-ai/SecureBERT2.0-base").
    """

    name: str
    huggingface_id: str


@dataclass
class DatasetSpec:
    """Complete specification for a neurotrace experiment.

    An agent fills this in by asking the user questions, then passes it
    to ``generate_from_spec()`` to produce the dataset and run config.

    Attributes
    ----------
    domain : str
        The knowledge domain being tested (e.g. "cybersecurity", "medicine").
    description : str
        One-sentence description of the experiment goal.
    models : list[ModelSpec]
        Models to compare. At least one required.
    facts : list[FactSpec]
        Factual associations to test. At least one required.
    variants : list[tuple[str, str]]
        (prefix, suffix) pairs for prompt variation. Defaults to 5 built-in
        variants if left empty.
    output_dir : str
        Directory for results. Defaults to "output".
    """

    domain: str
    description: str
    models: list[ModelSpec] = field(default_factory=list)
    facts: list[FactSpec] = field(default_factory=list)
    variants: list[tuple[str, str]] = field(default_factory=list)
    output_dir: str = "output"


# ---------------------------------------------------------------------------
# Questions an agent should ask (structured guide)
# ---------------------------------------------------------------------------

AGENT_QUESTIONS = [
    {
        "id": "domain",
        "question": "What knowledge domain do you want to test? (e.g. cybersecurity, medicine, law, finance)",
        "field": "domain",
        "type": "str",
        "required": True,
    },
    {
        "id": "description",
        "question": "In one sentence, what are you trying to find out?",
        "field": "description",
        "type": "str",
        "required": True,
    },
    {
        "id": "models",
        "question": "Which models do you want to compare? Provide a display name and HuggingFace model ID for each. (e.g. 'SecureBERT' -> 'cisco-ai/SecureBERT2.0-base')",
        "field": "models",
        "type": "list[ModelSpec]",
        "required": True,
        "min_items": 1,
    },
    {
        "id": "facts",
        "question": (
            "List the factual associations you want to test. For each, provide:\n"
            "  - A sentence template with {} where the subject goes\n"
            "  - The correct subject (clean_subject) and an incorrect alternative (corrupt_subject)\n"
            "  - The target token the model should predict\n"
            "  - A context word to corrupt (context_from -> context_to)\n"
            "Example: template='The attack that exploits {} injection', "
            "clean_subject='SQL', corrupt_subject='HTML', target='SQL', "
            "context_from='database', context_to='email'"
        ),
        "field": "facts",
        "type": "list[FactSpec]",
        "required": True,
        "min_items": 1,
    },
    {
        "id": "variants",
        "question": (
            "Do you want custom prompt variants (prefix/suffix pairs), "
            "or should I use the defaults? Defaults: bare, 'In {domain}, ...', "
            "'Quick check: ...', etc."
        ),
        "field": "variants",
        "type": "list[tuple[str, str]]",
        "required": False,
    },
    {
        "id": "output_dir",
        "question": "Where should results be saved? (default: 'output')",
        "field": "output_dir",
        "type": "str",
        "required": False,
    },
]


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def generate_from_spec(
    spec: DatasetSpec,
    save_path: Optional[str | Path] = None,
) -> tuple[list[dict], dict]:
    """
    Generate a neurotrace dataset and run config from a DatasetSpec.

    Parameters
    ----------
    spec : DatasetSpec
        Filled-in specification (from agent or manual construction).
    save_path : str or Path, optional
        If given, save the dataset JSON and a config JSON alongside it.

    Returns
    -------
    dataset : list[dict]
        The prompt-pair dataset, ready to pass to ``CausalTracer.trace()``.
    config : dict
        A run config dict with model info and metadata.
    """
    facts_tuples = [
        (f.clean_subject, f.corrupt_subject, f.template,
         f.target, f.context_from, f.context_to)
        for f in spec.facts
    ]

    variants = spec.variants if spec.variants else None  # None → use defaults

    out_path = None
    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(facts_tuples, variants=variants, output_path=out_path)

    config = {
        "domain": spec.domain,
        "description": spec.description,
        "models": {m.name: m.huggingface_id for m in spec.models},
        "num_facts": len(spec.facts),
        "num_prompts": len(dataset),
        "output_dir": spec.output_dir,
    }

    if save_path:
        config_path = Path(save_path).with_name("run_config.json")
        config_path.write_text(json.dumps(config, indent=2))
        print(f"Config saved -> {config_path}")

    return dataset, config


def spec_to_json(spec: DatasetSpec) -> str:
    """Serialise a DatasetSpec to JSON (for agent handoff)."""
    return json.dumps(asdict(spec), indent=2)


def spec_from_json(json_str: str) -> DatasetSpec:
    """Deserialise a DatasetSpec from JSON (from agent output)."""
    data = json.loads(json_str)
    data["models"] = [ModelSpec(**m) for m in data["models"]]
    data["facts"] = [FactSpec(**f) for f in data["facts"]]
    data["variants"] = [tuple(v) for v in data.get("variants", [])]
    return DatasetSpec(**data)


def get_schema() -> dict:
    """Return a JSON-schema-like description for agent validation."""
    return {
        "type": "DatasetSpec",
        "fields": {
            "domain": {"type": "str", "required": True, "example": "cybersecurity"},
            "description": {"type": "str", "required": True, "example": "Test whether SecureBERT stores cybersecurity facts differently from ModernBERT"},
            "models": {
                "type": "list[ModelSpec]",
                "required": True,
                "min_items": 1,
                "item_schema": {
                    "name": {"type": "str", "example": "SecureBERT"},
                    "huggingface_id": {"type": "str", "example": "cisco-ai/SecureBERT2.0-base"},
                },
            },
            "facts": {
                "type": "list[FactSpec]",
                "required": True,
                "min_items": 1,
                "item_schema": {
                    "clean_subject": {"type": "str", "example": "SQL"},
                    "corrupt_subject": {"type": "str", "example": "HTML"},
                    "template": {"type": "str", "example": "The attack that exploits input sanitization failures in a database is known as {} injection"},
                    "target": {"type": "str", "example": "SQL"},
                    "context_from": {"type": "str", "example": "database"},
                    "context_to": {"type": "str", "example": "email"},
                },
            },
            "variants": {
                "type": "list[tuple[str, str]]",
                "required": False,
                "default": "5 built-in variants",
                "example": [["In cybersecurity, ", "."], ["Quick check: ", "."]],
            },
            "output_dir": {"type": "str", "required": False, "default": "output"},
        },
    }
