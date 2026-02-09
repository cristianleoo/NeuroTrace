# neurotrace

**Activation patching for encoder-only transformers.**

Find out _where_ factual knowledge lives inside any HuggingFace Masked Language Model — layer by layer, token by token. Use it as a library, or let an AI agent drive the entire experiment for you.

![Mask-patch restoration curves](examples/securebert_vs_modernbert/output/fig1_mask_patch_comparison.png)

*Example output: causal trace comparing SecureBERT 2.0 vs ModernBERT on cybersecurity facts. The spike at layer 18 shows where factual knowledge is stored.*

## Installation

```bash
git clone https://github.com/your-repo/neurotrace.git
cd neurotrace

# Everything included: tracing, charts, AI agents, and all LLM providers
uv venv && uv pip install -e .

# Then just run it
uv run neurotrace
```

## Quick start — Interactive CLI

```bash
# Launch the interactive session
neurotrace
```

The CLI walks you through everything with a polished, menu-driven interface:

```
╭──────────────────────────────────────────────────────────╮
│                                                          │
│    n e u r o t r a c e                                   │
│                                                          │
│    Activation patching for encoder-only models.          │
│    Find where factual knowledge lives,                   │
│    layer by layer, token by token.                       │
│                                                          │
╰──────────────────────────────────────────────────────────╯

     1    dataset     Build experiment facts via AI conversation
     2    trace       Run activation patching on your models
     3    charts      Generate visualizations from trace results
     4    interpret   Structured analysis of findings
     5    run         Full pipeline: dataset -> trace -> charts -> interpret
     6    settings    Output directory, device, LLM provider
     7    status      Current session state
     0    quit        Exit neurotrace

  neurotrace >
```

**Dataset building is AI-powered.** When you pick `dataset`, a conversational agent interviews you about your domain, models, and facts, then generates the dataset automatically. If you don't have the agents extra installed, a guided fallback walks you through it step by step.

The session remembers your dataset, models, and results as you go — build a dataset in step 1, trace it in step 2, chart it in step 3, all without re-entering paths. Or pick `run` to do the whole pipeline in one go.

## Quick start — Library mode

```python
from neurotrace import CausalTracer, build_dataset, plot_comparison

facts = [
    ("SQL", "HTML",
     "The attack that exploits input sanitization failures in a database is known as {} injection",
     "SQL", "database", "email"),
]

dataset = build_dataset(facts)

tracer = CausalTracer("MyModel", "answerdotai/ModernBERT-base")
result = tracer.trace(dataset)
tracer.release()

plot_comparison({"MyModel": result.to_dict()}, save_path="trace.png")
```

## Quick start — Agent mode

Let a Strands agent drive the entire experiment through conversation:

```python
from neurotrace.providers import get_model
from neurotrace.agents import create_orchestrator

# Pick your LLM provider
model = get_model("anthropic", client_args={"api_key": "sk-..."})
# model = get_model("openai", model_id="gpt-4o")
# model = get_model("bedrock")
# model = get_model("gemini")

agent = create_orchestrator(model=model)

# The agent generates facts, runs tracing, creates charts, interprets results
agent("Compare SecureBERT vs ModernBERT on cybersecurity knowledge. "
      "Generate 10 facts about common attacks and vulnerabilities.")
```

Or use the dataset agent to interactively build a dataset:

```python
from neurotrace.agents import create_dataset_agent

agent = create_dataset_agent(model=model)
agent("I want to test medical knowledge — drug-disease associations")
```

## How it works

Run the model on a correct prompt and a corrupted one. Then, layer by layer, transplant clean activations into the corrupt run and measure recovery. Layers that restore the correct answer are where the knowledge lives.

![How activation patching works](examples/securebert_vs_modernbert/output/fig3_patching_flow.png)

*The patching procedure: two parallel forward passes, one transplant.*

See [the full article](medium_article.md) for a detailed narrative walkthrough with all five chart types.

## Supported architectures

Any HuggingFace `AutoModelForMaskedLM`:

| Architecture | Example model |
|---|---|
| ModernBERT | `answerdotai/ModernBERT-base` |
| RoBERTa | `roberta-base` |
| BERT | `bert-base-uncased` |
| DeBERTa | `microsoft/deberta-v3-base` |

Architecture detection is automatic.

## LLM providers (for agents)

| Provider | Install | Model example |
|---|---|---|
| AWS Bedrock | `.[agents,bedrock]` | `anthropic.claude-sonnet-4-20250514-v1:0` |
| Anthropic | `.[agents,anthropic]` | `claude-sonnet-4-20250514` |
| OpenAI | `.[agents,openai]` | `gpt-4o` |
| Gemini | `.[agents,gemini]` | `gemini/gemini-2.5-flash` |

```python
from neurotrace.providers import get_model

model = get_model("anthropic", client_args={"api_key": "..."})
model = get_model("openai", model_id="gpt-4o-mini")
model = get_model("bedrock")  # uses AWS credentials
model = get_model("gemini")   # uses GEMINI_API_KEY env var
```

## Visualisations

Five chart types out of the box:

| Chart | What it shows |
|---|---|
| **Comparison line chart** | Per-layer restoration scores, one line per model |
| **Context-patch line chart** | Same, but patching the context word instead of `[MASK]` |
| **Patching flow diagram** | Annotated visual of the clean-to-corrupt transplant |
| **Heatmap** | Layer x model grid of restoration scores |
| **Peak bar chart** | Side-by-side peak layer and magnitude comparison |

## Examples

- **[SecureBERT vs ModernBERT](examples/securebert_vs_modernbert/)** — Library mode, 50 cybersecurity fact pairs

## Project structure

```
neurotrace/
├── src/
│   └── neurotrace/
│       ├── __init__.py              # Public API
│       ├── cli.py                   # Interactive CLI (neurotrace command)
│       ├── tracer.py                # CausalTracer — core patching engine
│       ├── dataset.py               # build_dataset() / load_dataset()
│       ├── viz.py                   # 5 chart types
│       ├── agent_dataset.py         # DatasetSpec schema & builder
│       ├── providers/
│       │   ├── __init__.py
│       │   └── factory.py           # get_model() — Bedrock/Anthropic/OpenAI/Gemini
│       └── agents/
│           ├── __init__.py
│           ├── tools.py             # @tool wrappers for Strands
│           ├── dataset_agent.py     # Interactive dataset generation agent
│           └── orchestrator.py      # Full experiment orchestrator agent
├── examples/
│   └── securebert_vs_modernbert/
├── skill.md                         # Agent protocol (Claude Code, OpenClaw)
├── medium_article.md                # Detailed narrative walkthrough
├── .env.example                     # Environment variable template
├── pyproject.toml
└── .gitignore
```

## For AI agents

See [`skill.md`](skill.md) for a complete protocol that AI agents (Claude Code, Cursor, OpenClaw) can follow to run neurotrace experiments autonomously.
