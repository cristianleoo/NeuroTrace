"""
neurotrace — Activation patching for encoder-only transformer models.

Locate where factual knowledge lives inside any HuggingFace MLM by running
controlled causal interventions layer-by-layer.

Core (no extra dependencies):
    CausalTracer, build_dataset, load_dataset, plot_*

Agent-driven (requires strands-agents):
    neurotrace.agents     — Strands agents for dataset gen & orchestration
    neurotrace.providers  — LLM provider factory (Bedrock, Anthropic, OpenAI, Gemini)
"""

# ── Core (always available) ─────────────────────────────────────────────
from neurotrace.tracer import CausalTracer
from neurotrace.dataset import build_dataset, load_dataset
from neurotrace.viz import (
    plot_comparison,
    plot_patching_flow,
    plot_heatmap,
    plot_peak_bars,
)
from neurotrace.agent_dataset import (
    DatasetSpec,
    FactSpec,
    ModelSpec,
    generate_from_spec,
)

__all__ = [
    # Core
    "CausalTracer",
    "build_dataset",
    "load_dataset",
    "plot_comparison",
    "plot_patching_flow",
    "plot_heatmap",
    "plot_peak_bars",
    # Spec
    "DatasetSpec",
    "FactSpec",
    "ModelSpec",
    "generate_from_spec",
]
