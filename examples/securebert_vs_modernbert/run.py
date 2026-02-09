#!/usr/bin/env python3
"""
Example: SecureBERT 2.0 vs ModernBERT — Causal Tracing on Cybersecurity Facts

This script demonstrates the full workflow:
    1. Build a cybersecurity fact dataset (clean/corrupted prompt pairs)
    2. Run causal tracing on both models
    3. Generate four publication-ready charts
    4. Save numerical results to JSON

Usage:
    cd examples/securebert_vs_modernbert
    python run.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running from the examples directory without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neurotrace import (
    CausalTracer,
    build_dataset,
    plot_comparison,
    plot_patching_flow,
    plot_heatmap,
    plot_peak_bars,
)
from neurotrace.tracer import save_results

# ── 1. Dataset ──────────────────────────────────────────────────────────────

FACTS = [
    # (clean_subject, corrupt_subject, template, target, context_from, context_to)
    ("SQL", "HTML",
     "The attack that exploits input sanitization failures in a database is known as {} injection",
     "SQL", "database", "email"),
    ("Phishing", "DDoS",
     "A social engineering attack that uses fraudulent emails is called {}",
     "Phishing", "emails", "texts"),
    ("Ransomware", "Spyware",
     "Malware that encrypts user data and demands payment is called {}",
     "Ransomware", "payment", "access"),
    ("XSS", "CSRF",
     "Injecting malicious scripts into trusted websites is known as {}",
     "XSS", "websites", "documents"),
    ("Zero-day", "Legacy",
     "An attack that exploits a previously unknown vulnerability is a {} exploit",
     "Zero-day", "unknown", "patched"),
    ("Rootkit", "Adware",
     "Malware designed to gain unauthorized root access while hiding its presence is a {}",
     "Rootkit", "root", "user"),
    ("Man-in-the-middle", "Brute-force",
     "An attack where the adversary intercepts communication between two parties is a {}",
     "Man-in-the-middle", "communication", "storage"),
    ("Botnet", "Firewall",
     "A network of infected computers controlled by an attacker is called a {}",
     "Botnet", "infected", "isolated"),
    ("Hash", "Salt",
     "A one-way mathematical function used to verify data integrity is a {}",
     "Hash", "integrity", "speed"),
    ("Salting", "Hashing",
     "Adding random data to a password before hashing it is called {}",
     "Salting", "password", "file"),
]

VARIANTS = [
    ("", ""),
    ("In cybersecurity, ", "."),
    ("In infosec, ", "."),
    ("Quick check: ", "."),
    ("Security 101: ", "."),
]

# ── 2. Models ───────────────────────────────────────────────────────────────

MODELS = {
    "ModernBERT": "answerdotai/ModernBERT-base",
    "SecureBERT": "cisco-ai/SecureBERT2.0-base",
}


# ── 3. Run ──────────────────────────────────────────────────────────────────

def main():
    out = Path("output")
    out.mkdir(exist_ok=True)

    print("Building dataset …")
    dataset = build_dataset(
        FACTS,
        variants=VARIANTS,
        output_path=out / "security_causal_dataset.json",
    )
    print(f"  {len(dataset)} prompt pairs ready.\n")

    # ── Trace each model ────────────────────────────────────────────────
    trace_results = []
    results_dict = {}

    for name, model_id in MODELS.items():
        print(f"Loading {name} ({model_id}) …")
        tracer = CausalTracer(name, model_id)
        result = tracer.trace(dataset)
        trace_results.append(result)
        results_dict[name] = result.to_dict()
        tracer.release()
        print(f"  Done — peak mask-patch at layer {result.peak_layer()[0]}\n")

    # ── Save results ────────────────────────────────────────────────────
    save_results(trace_results, out / "causal_trace_results.json")
    print("Numerical results saved.\n")

    # ── Generate charts ─────────────────────────────────────────────────
    print("Generating charts …")

    # Chart 1 — classic comparison (mask-patch)
    plot_comparison(
        results_dict,
        curve="mask_patch",
        title="Mask-Patch: Probability Restoration by Layer",
        save_path=out / "fig1_mask_patch_comparison.png",
    )

    # Chart 2 — classic comparison (context-patch)
    plot_comparison(
        results_dict,
        curve="context_patch",
        title="Context-Patch: Probability Restoration by Layer",
        save_path=out / "fig2_context_patch_comparison.png",
    )

    # Chart 3 — patching flow diagram
    peak_layer = trace_results[0].peak_layer()[0]
    plot_patching_flow(
        num_layers=trace_results[0].num_layers,
        highlighted_layer=peak_layer,
        save_path=out / "fig3_patching_flow.png",
    )

    # Chart 4 — heatmap
    plot_heatmap(
        results_dict,
        curve="mask_patch",
        title="Mask-Patch Restoration Heatmap",
        save_path=out / "fig4_heatmap.png",
    )

    # Chart 5 — peak bars
    plot_peak_bars(
        results_dict,
        save_path=out / "fig5_peak_bars.png",
    )

    print("\nAll done. Check the output/ folder for charts and results.")


if __name__ == "__main__":
    main()
