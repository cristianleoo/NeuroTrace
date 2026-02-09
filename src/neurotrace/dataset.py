"""
Dataset helpers for causal tracing experiments.

Provides a builder for creating clean/corrupted prompt pairs and a loader
for JSON datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def build_dataset(
    facts: list[tuple],
    variants: Optional[list[tuple[str, str]]] = None,
    output_path: Optional[str | Path] = None,
) -> list[dict]:
    """
    Build a causal-tracing dataset from a list of fact tuples.

    Parameters
    ----------
    facts : list of tuples
        Each tuple is:
            (clean_subject, corrupt_subject, template, target, context_from, context_to)
        The *template* must contain ``{}`` where the subject goes, and
        ``[MASK]`` will be inserted automatically.
    variants : list of (prefix, suffix) pairs, optional
        Prompt variants to multiply the dataset.  Defaults to five variants.
    output_path : str or Path, optional
        If given, write the dataset to a JSON file.

    Returns
    -------
    list of dict
        Each dict has keys:
            clean_subject, corrupt_subject, template, context_from, context_to,
            clean_prompt, corrupt_prompt, mask_prompt, corrupt_mask_prompt, target.
    """
    if variants is None:
        variants = [
            ("", ""),
            ("In cybersecurity, ", "."),
            ("In infosec, ", "."),
            ("Quick check: ", "."),
            ("Security 101: ", "."),
        ]

    dataset: list[dict] = []

    for fact in facts:
        clean_sub, corr_sub, template, target, ctx_from, ctx_to = fact
        for prefix, suffix in variants:
            var_template = f"{prefix}{template}{suffix}"
            mask_prompt = var_template.format("[MASK]")
            corrupt_template = var_template.replace(ctx_from, ctx_to, 1)
            corrupt_mask_prompt = corrupt_template.format("[MASK]")

            dataset.append(
                {
                    "clean_subject": clean_sub,
                    "corrupt_subject": corr_sub,
                    "template": var_template,
                    "context_from": ctx_from,
                    "context_to": ctx_to,
                    "clean_prompt": var_template.format(clean_sub),
                    "corrupt_prompt": var_template.format(corr_sub),
                    "mask_prompt": mask_prompt,
                    "corrupt_mask_prompt": corrupt_mask_prompt,
                    "target": target,
                }
            )

    if output_path:
        Path(output_path).write_text(json.dumps(dataset, indent=2))
        print(f"Saved {len(dataset)} items -> {output_path}")

    return dataset


def load_dataset(path: str | Path) -> list[dict]:
    """Load a dataset from a JSON file."""
    return json.loads(Path(path).read_text())
