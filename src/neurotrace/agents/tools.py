"""
Strands tool wrappers for neurotrace core functionality.

Each function is decorated with @tool so Strands agents can call them.
The agent decides when and how to invoke these based on the conversation.

Requires: pip install 'neurotrace[agents]'
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from strands import tool
except ImportError:
    # Allow the module to be importable for inspection even without strands.
    # The functions won't be usable as tools, but their signatures are visible.
    def tool(fn=None, **kwargs):  # type: ignore
        if fn is not None:
            return fn
        return lambda f: f


# JSON schema for structured output
FACTS_JSON_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["clean_subject", "corrupt_subject", "template", "target", "context_from", "context_to"],
        "properties": {
            "clean_subject": {"type": "string", "description": "The correct answer (e.g. 'SQL')"},
            "corrupt_subject": {"type": "string", "description": "A plausible but wrong alternative (e.g. 'HTML')"},
            "template": {"type": "string", "description": "Sentence with {} where subject goes (e.g. 'The attack that exploits {} injection')"},
            "target": {"type": "string", "description": "Token to predict (usually same as clean_subject)"},
            "context_from": {"type": "string", "description": "Word in template that supports correct answer (e.g. 'database')"},
            "context_to": {"type": "string", "description": "Replacement that shifts meaning (e.g. 'email')"},
        },
    },
}


@tool
def generate_dataset(
    facts_json: str,
    variants_json: str = "",
    output_path: str = "",
) -> str:
    """Generate a neurotrace dataset from a JSON array of fact objects.

    Args:
        facts_json: A JSON array of fact objects. Each object MUST have these exact keys:
            clean_subject (str), corrupt_subject (str), template (str with {}),
            target (str), context_from (str), context_to (str).
        variants_json: Optional JSON array of [prefix, suffix] pairs for prompt variants.
            If empty, uses 5 built-in variants.
        output_path: Optional file path to save the dataset JSON.
    """
    from neurotrace.dataset import build_dataset

    try:
        facts_raw = json.loads(facts_json)
    except json.JSONDecodeError as e:
        return json.dumps({
            "status": "error",
            "error": f"Invalid JSON: {e}",
            "hint": "facts_json must be a valid JSON array of objects.",
        })

    if not isinstance(facts_raw, list):
        return json.dumps({
            "status": "error",
            "error": "facts_json must be a JSON array, not an object or string.",
        })

    if not facts_raw:
        return json.dumps({
            "status": "error",
            "error": "facts_json array is empty. Need at least one fact.",
        })

    # Validate and extract facts
    required_keys = {"clean_subject", "corrupt_subject", "template", "target", "context_from", "context_to"}
    facts_tuples = []
    errors = []

    for i, f in enumerate(facts_raw, 1):
        if not isinstance(f, dict):
            errors.append(f"Fact {i}: must be an object, got {type(f).__name__}")
            continue
        missing = required_keys - set(f.keys())
        if missing:
            errors.append(f"Fact {i}: missing keys: {', '.join(sorted(missing))}")
            continue
        # Check template has {}
        if "{}" not in f["template"]:
            errors.append(f"Fact {i}: template must contain '{{}}' placeholder")
            continue
        facts_tuples.append((
            f["clean_subject"],
            f["corrupt_subject"],
            f["template"],
            f["target"],
            f["context_from"],
            f["context_to"],
        ))

    if errors:
        return json.dumps({
            "status": "error",
            "error": "Validation failed",
            "details": errors,
            "hint": "Each fact must be an object with keys: clean_subject, corrupt_subject, template (with {}), target, context_from, context_to",
        })

    variants = None
    if variants_json:
        try:
            variants_raw = json.loads(variants_json)
            if isinstance(variants_raw, list):
                variants = [tuple(v) if isinstance(v, list) and len(v) == 2 else None for v in variants_raw]
                variants = [v for v in variants if v is not None]
        except json.JSONDecodeError:
            pass  # Use defaults

    path = output_path if output_path else None
    try:
        dataset = build_dataset(facts_tuples, variants=variants, output_path=path)
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error": f"Dataset build failed: {e}",
        })

    return json.dumps({
        "status": "success",
        "num_prompts": len(dataset),
        "sample": dataset[0] if dataset else None,
        "output_path": output_path or "(in memory)",
    })


@tool
def run_trace(
    model_name: str,
    huggingface_id: str,
    dataset_path: str,
    output_path: str = "",
) -> str:
    """Run causal tracing on a HuggingFace model using a neurotrace dataset.

    Args:
        model_name: Display name for the model (e.g. "SecureBERT").
        huggingface_id: HuggingFace model identifier (e.g. "cisco-ai/SecureBERT2.0-base").
        dataset_path: Path to the dataset JSON file.
        output_path: Optional path to save trace results JSON.
    """
    from neurotrace.tracer import CausalTracer, save_results
    from neurotrace.dataset import load_dataset

    dataset = load_dataset(dataset_path)
    tracer = CausalTracer(model_name, huggingface_id)
    result = tracer.trace(dataset)
    tracer.release()

    if output_path:
        save_results([result], output_path)

    peak_layer, peak_val = result.peak_layer()
    return json.dumps({
        "status": "success",
        "model_name": model_name,
        "num_layers": result.num_layers,
        "num_facts": result.num_facts,
        "peak_layer": peak_layer,
        "peak_value": peak_val,
        "clean_minus_corrupt": result.clean_minus_corrupt,
        "output_path": output_path or "(in memory)",
    })


@tool
def generate_charts(
    results_path: str,
    output_dir: str = "output",
) -> str:
    """Generate all five neurotrace charts from a trace results JSON file.

    Args:
        results_path: Path to the causal_trace_results.json file.
        output_dir: Directory to save the chart PNGs.
    """
    from neurotrace.tracer import load_results
    from neurotrace.viz import (
        plot_comparison,
        plot_patching_flow,
        plot_heatmap,
        plot_peak_bars,
    )
    import numpy as np

    raw = load_results(results_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_comparison(raw, curve="mask_patch",
        title="Mask-Patch: Probability Restoration by Layer",
        save_path=out / "fig1_mask_patch.png")

    plot_comparison(raw, curve="context_patch",
        title="Context-Patch: Probability Restoration by Layer",
        save_path=out / "fig2_context_patch.png")

    # Find peak layer from first model for the flow diagram
    first_model = next(iter(raw.values()))
    scores = first_model["mask_patch"]
    peak = int(np.argmax(scores))
    num_layers = len(scores)

    plot_patching_flow(num_layers=num_layers,
        highlighted_layer=peak, save_path=out / "fig3_flow.png")

    plot_heatmap(raw, save_path=out / "fig4_heatmap.png")

    plot_peak_bars(raw, save_path=out / "fig5_peaks.png")

    return json.dumps({
        "status": "success",
        "charts": [
            str(out / "fig1_mask_patch.png"),
            str(out / "fig2_context_patch.png"),
            str(out / "fig3_flow.png"),
            str(out / "fig4_heatmap.png"),
            str(out / "fig5_peaks.png"),
        ],
    })


@tool
def interpret_results(results_path: str) -> str:
    """Read trace results and produce a structured interpretation summary.

    Args:
        results_path: Path to the causal_trace_results.json file.
    """
    from neurotrace.tracer import load_results
    import numpy as np

    raw = load_results(results_path)

    summary = []
    for name, data in raw.items():
        mask_scores = data["mask_patch"]
        ctx_scores = data["context_patch"]
        peak_layer = int(np.argmax(mask_scores))
        peak_val = mask_scores[peak_layer]
        ctx_peak = max(ctx_scores)
        cmc = data.get("clean_minus_corrupt", 0)

        summary.append({
            "model": name,
            "peak_layer": peak_layer,
            "peak_magnitude": peak_val,
            "context_patch_max": ctx_peak,
            "clean_minus_corrupt": cmc,
            "interpretation": {
                "knowledge_location": f"Layer {peak_layer} (out of {len(mask_scores)})",
                "context_dependency": "low" if abs(ctx_peak) < abs(peak_val) * 0.01 else "moderate",
                "factual_entrenchment": "strong" if cmc < 0 else "normal",
            },
        })

    return json.dumps({"models": summary}, indent=2)


# Export all tools as a list for easy agent construction
ALL_TOOLS = [generate_dataset, run_trace, generate_charts, interpret_results]
