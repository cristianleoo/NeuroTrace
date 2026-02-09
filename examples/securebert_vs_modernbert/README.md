# SecureBERT 2.0 vs ModernBERT — Causal Tracing Example

This example runs an activation-patching experiment to compare where
cybersecurity factual knowledge lives inside SecureBERT 2.0 versus the
baseline ModernBERT.

## Quick start

```bash
# From the repo root
cd examples/securebert_vs_modernbert
python run.py
```

## What it produces

All outputs land in `output/`:

| File | Description |
|------|-------------|
| `security_causal_dataset.json` | 50 clean/corrupted prompt pairs |
| `causal_trace_results.json` | Per-layer restoration scores |
| `fig1_mask_patch_comparison.png` | Mask-patch line chart |
| `fig2_context_patch_comparison.png` | Context-patch line chart |
| `fig3_patching_flow.png` | How activation patching works (diagram) |
| `fig4_heatmap.png` | Layer × model heatmap |
| `fig5_peak_bars.png` | Peak layer & magnitude bar chart |

## Adapting for your own models

Edit `MODELS` and `FACTS` in `run.py`. The `neurotrace` library works
with any HuggingFace `AutoModelForMaskedLM` (BERT, RoBERTa, DeBERTa,
ModernBERT, etc.).
