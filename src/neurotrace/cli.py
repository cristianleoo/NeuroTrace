"""
neurotrace — Interactive CLI.

Launch with ``neurotrace`` or ``uv run neurotrace``.
Everything is driven from a single menu loop: build datasets via an AI
conversation, run tracing, generate charts, and interpret results.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

_THEME = Theme(
    {
        "info": "cyan",
        "success": "bold green",
        "warn": "yellow",
        "err": "bold red",
        "accent": "bold cyan",
        "muted": "dim",
    }
)
console = Console(theme=_THEME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_env() -> None:
    """Load ``.env`` if present (simple ``key=value`` parser, no deps)."""
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line_stripped = line.strip()
        if not line_stripped or line_stripped.startswith("#"):
            continue
        if "=" in line_stripped:
            key, _, value = line_stripped.partition("=")
            key, value = key.strip(), value.strip()
            if key and key not in os.environ:
                os.environ[key] = value


def _save_env_key(key: str, value: str) -> None:
    """Persist a single key=value to ``.env``; update if key exists, else append."""
    env_path = Path.cwd() / ".env"
    lines: list[str] = []
    if env_path.exists():
        content = env_path.read_text()
        found = False
        for line in content.splitlines():
            if line.strip().startswith("#") or "=" not in line:
                lines.append(line)
                continue
            k, _, _ = line.partition("=")
            if k.strip() == key:
                lines.append(f"{key}={value}")
                found = True
            else:
                lines.append(line)
        if not found:
            lines.append(f"{key}={value}")
    else:
        lines.append(f"{key}={value}")

    env_path.write_text("\n".join(lines) + "\n")


def _agents_available() -> bool:
    """Return True if strands-agents is importable."""
    try:
        import strands  # noqa: F401
        return True
    except ImportError:
        return False


def _select(
    message: str,
    choices: list[tuple[str, str]],
    default_value: str | None = None,
) -> str | None:
    """
    Show an arrow-key select list. choices = [(display_label, value), ...].
    Returns the selected value or None if cancelled. Falls back to Prompt.ask when not a TTY.
    """
    if not choices:
        return None
    default_idx = 0
    if default_value:
        for i, (_, v) in enumerate(choices):
            if v == default_value:
                default_idx = i
                break

    if sys.stdin.isatty():
        try:
            import questionary
            q_choices = [
                questionary.Choice(title=label, value=val)
                for label, val in choices
            ]
            return questionary.select(
                message,
                choices=q_choices,
                default=q_choices[default_idx],
            ).ask()
        except Exception:
            pass

    # Non-TTY or questionary failed: fall back to numbered prompt
    for i, (label, val) in enumerate(choices, 1):
        console.print(f"    [bold]{i}[/bold]. {label}")
    default = choices[default_idx][1]
    raw = Prompt.ask(f"\n  {message}", default=default)
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(choices):
            return choices[idx][1]
    except ValueError:
        pass
    for _, val in choices:
        if val == raw:
            return val
    return raw or default


def _confirm(message: str, default: bool = True) -> bool:
    """Yes/No prompt via arrow-key select; avoids Y/N parsing issues with questionary."""
    choices = [("Yes", "y"), ("No", "n")]
    default_value = "y" if default else "n"
    result = _select(message, choices, default_value=default_value)
    return result == "y"


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

class Session:
    """Persistent state for the interactive session."""

    def __init__(self) -> None:
        default_out = os.environ.get("NEUROTRACE_OUTPUT_DIR", "output")
        self.output_dir = Path(default_out)
        self.dataset_path: Path | None = None
        self.results_path: Path | None = None
        self.models: list[tuple[str, str]] = []
        self.device: str | None = os.environ.get("NEUROTRACE_DEVICE")
        self.provider = os.environ.get("NEUROTRACE_PROVIDER")
        self.provider_model_id = os.environ.get("NEUROTRACE_MODEL_ID")
        self._llm_model: object | None = None

    def ensure_output(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def get_llm_model(self):
        """Create (or return cached) Strands model for agent work."""
        if self._llm_model is not None:
            return self._llm_model
        if not self.provider:
            return None
        from neurotrace.providers import get_model

        client_args = _build_client_args(self.provider)
        self._llm_model = get_model(
            provider=self.provider,
            model_id=self.provider_model_id,
            client_args=client_args if client_args else None,
        )
        return self._llm_model


def _build_client_args(provider: str) -> dict:
    args: dict[str, str] = {}
    key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    env_key = key_map.get(provider)
    if env_key:
        val = os.environ.get(env_key)
        if val:
            args["api_key"] = val
    return args


# ---------------------------------------------------------------------------
# Banner & menu
# ---------------------------------------------------------------------------

def show_banner() -> None:
    title = Text()
    title.append("n e u r o t r a c e", style="bold cyan")
    body = Text()
    body.append("Activation patching for encoder-only models.\n", style="dim")
    body.append("Find where factual knowledge lives,\n", style="dim")
    body.append("layer by layer, token by token.", style="dim")

    content = Text()
    content.append_text(title)
    content.append("\n\n")
    content.append_text(body)

    console.print()
    console.print(
        Panel(content, box=box.ROUNDED, border_style="cyan", padding=(1, 4))
    )


# Menu choices for arrow-key selection: (display, value)
MENU_CHOICES = [
    ("1  dataset — Build experiment facts via AI conversation", "1"),
    ("2  trace — Run activation patching on your models", "2"),
    ("3  charts — Generate visualizations from trace results", "3"),
    ("4  interpret — Structured analysis of findings", "4"),
    ("5  run — Full pipeline: dataset → trace → charts → interpret", "5"),
    ("6  settings — Output directory, device, LLM provider", "6"),
    ("7  status — Current session state", "7"),
    ("0  quit — Exit neurotrace", "0"),
]


def show_menu() -> None:
    console.print()
    console.print("  [bold]What would you like to do?[/bold]")
    console.print()


# ---------------------------------------------------------------------------
# Provider setup
# ---------------------------------------------------------------------------

def _validate_provider(s: Session) -> bool:
    """Send a minimal test call to verify the provider is reachable."""
    try:
        s._llm_model = None  # force fresh creation
        model = s.get_llm_model()
        if model is None:
            console.print("  [err]No provider configured.[/err]")
            return False

        from strands import Agent

        test_agent = Agent(
            model=model,
            system_prompt="Reply with exactly one word: OK",
        )
        # Suppress the agent's streaming output
        with contextlib.redirect_stdout(io.StringIO()):
            test_agent("test")

        return True
    except Exception as exc:
        # Trim long error messages to the first meaningful line
        msg = str(exc).split("\n")[0][:200]
        console.print(f"\n  [err]Validation failed: {msg}[/err]")
        return False


def _setup_provider(s: Session) -> None:
    """Interactive LLM provider configuration."""
    from neurotrace.providers import list_providers

    providers = list_providers()
    choices = [(f"{p} (current)" if p == s.provider else p, p) for p in providers]
    provider = _select("\n  Provider", choices, default_value=s.provider or "anthropic")
    if provider is None:
        return
    s.provider = provider

    # Ask for missing API keys and persist to .env
    key_prompts = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    env_var = key_prompts.get(provider)
    if env_var:
        existing = os.environ.get(env_var)
        if existing:
            console.print(f"  {env_var}: [muted]***[/muted]")
            if _confirm(f"  Replace {env_var}?", default=False):
                key = Prompt.ask(
                    f"  {env_var}",
                    password=True,
                    default="",
                    show_default=False,
                )
                if key:
                    os.environ[env_var] = key
                    _save_env_key(env_var, key)
                    console.print("  [muted]Saved to .env[/muted]")
        else:
            key = Prompt.ask(
                f"  {env_var}",
                password=True,
                default="",
                show_default=False,
            )
            if key:
                os.environ[env_var] = key
                _save_env_key(env_var, key)
                console.print("  [muted]Saved to .env[/muted]")

    model_id = Prompt.ask(
        "  Model ID [muted](enter for default)[/muted]", default=""
    )
    s.provider_model_id = model_id or None
    if model_id:
        _save_env_key("NEUROTRACE_MODEL_ID", model_id)
    s._llm_model = None  # invalidate cache

    # Persist provider for next run
    _save_env_key("NEUROTRACE_PROVIDER", provider)

    # Validate the connection
    console.print()
    with console.status("  Validating connection..."):
        ok = _validate_provider(s)
    if ok:
        console.print("  [success]Provider validated and ready.[/success]")
    else:
        console.print("  [warn]Provider saved but validation failed.[/warn]")
        console.print(
            "  [muted]Check your API key / model ID and reconfigure from settings.[/muted]"
        )


# ---------------------------------------------------------------------------
# Dataset action
# ---------------------------------------------------------------------------

_FACT_GEN_PROMPT = """\
Generate {num_facts} diverse factual associations for testing whether \
encoder-only language models (BERT, RoBERTa, ModernBERT, etc.) store \
**{domain}** knowledge.

Experiment goal: {description}

Return **ONLY** a JSON array.  Each object must have these exact keys:
- clean_subject   — the correct answer (e.g. "SQL"), SINGLE TOKEN only
- corrupt_subject — a plausible but wrong alternative from the same category (e.g. "HTML")
- template        — a natural sentence with {{}} where the subject goes
- target          — the token the model should predict (usually same as clean_subject)
- context_from    — a word already in the template that anchors the correct answer (e.g. "database")
- context_to      — a replacement that shifts meaning away (e.g. "email")

Rules:
- Each fact must have an unambiguous correct answer.
- The corruption must be semantically meaningful, not random noise.
- Templates should read as natural fill-in-the-blank sentences.
- Keep every target to a SINGLE token (the model predicts one [MASK] token).
- Cover diverse sub-topics within {domain}.

Return the JSON array and nothing else — no markdown fences, no explanation.
"""


def _extract_json_array(text: str) -> list[dict] | None:
    """Best-effort extraction of a JSON array from LLM output."""
    import re

    text = text.strip()
    # Direct parse
    if text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    # Inside markdown code block
    m = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # Anywhere in the text
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


_REQUIRED_FACT_KEYS = {
    "clean_subject",
    "corrupt_subject",
    "template",
    "target",
    "context_from",
    "context_to",
}


def _auto_generate_facts(
    s: Session, domain: str, description: str, num_facts: int = 12
) -> list[dict] | None:
    """Use the session LLM to generate facts in one shot."""
    model = s.get_llm_model()
    if model is None:
        return None

    from strands import Agent

    agent = Agent(
        model=model,
        system_prompt="You are a dataset generator.  Output only valid JSON.",
    )
    prompt = _FACT_GEN_PROMPT.format(
        num_facts=num_facts, domain=domain, description=description
    )

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        agent(prompt)

    facts = _extract_json_array(buf.getvalue())
    if facts is None:
        return None

    # Validate schema
    valid = [f for f in facts if _REQUIRED_FACT_KEYS.issubset(f.keys())]
    return valid or None


def _show_facts_table(facts: list[dict]) -> None:
    """Print a compact table of generated facts."""
    t = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold",
        padding=(0, 1),
    )
    t.add_column("#", style="dim", width=3, justify="right")
    t.add_column("Clean", style="bold green", max_width=16)
    t.add_column("Corrupt", style="bold red", max_width=16)
    t.add_column("Template", style="dim", max_width=56, overflow="ellipsis")

    for i, f in enumerate(facts, 1):
        t.add_row(str(i), f["clean_subject"], f["corrupt_subject"], f["template"])

    console.print()
    console.print(t)


def action_dataset(s: Session) -> None:
    console.print()
    console.print(Rule("Dataset Builder", style="cyan"))

    if not s.provider:
        console.print(
            "\n  [muted]An AI agent will interview you about your experiment."
            "\n  First, pick an LLM provider.[/muted]"
        )
        _setup_provider(s)

    # Try conversational agent first
    try:
        _dataset_agent_flow(s)
        return
    except Exception as exc:
        console.print(f"\n  [err]Agent conversation failed: {exc}[/err]")
        console.print("  [muted]Switching to guided mode...[/muted]")

    # Guided mode (still uses LLM for fact generation)
    _dataset_guided_flow(s)


def _dataset_agent_flow(s: Session) -> None:
    """Drive dataset creation through a conversational Strands agent."""
    from neurotrace.agents import create_dataset_agent

    s.ensure_output()
    dataset_path = s.output_dir / "dataset.json"

    model = s.get_llm_model()
    if model is None:
        raise RuntimeError("No LLM model configured.")

    agent = create_dataset_agent(model=model, output_path=str(dataset_path))

    console.print(
        Panel(
            "The AI will interview you about your experiment and\n"
            "generate the dataset when it has enough information.\n\n"
            "[muted]Respond naturally.  Send an empty line to finish.[/muted]",
            border_style="cyan",
        )
    )

    # Kick off the conversation
    initial = (
        "I want to create a causal-tracing dataset for an activation patching "
        f"experiment. When you generate it, save the output to: {dataset_path}\n\n"
        "Start by asking me what domain I want to test."
    )
    try:
        agent(initial)
        print()

        while True:
            try:
                user_input = console.input("[bold green]  you[/bold green] > ").strip()
            except EOFError:
                break
            if not user_input:
                break
            agent(user_input)
            print()
            # Auto-exit as soon as a dataset is generated.
            if dataset_path.exists():
                break
    except KeyboardInterrupt:
        console.print("\n  [muted]Conversation ended.[/muted]")

    # Detect saved dataset
    if dataset_path.exists():
        s.dataset_path = dataset_path
        data = json.loads(dataset_path.read_text())
        console.print(
            f"\n  [success]Dataset ready: {len(data)} prompt pairs -> {dataset_path}[/success]"
        )
    else:
        # Fallback: scan output dir for any dataset-like JSON
        for f in sorted(s.output_dir.glob("*.json")):
            if f.name == "run_config.json":
                continue
            try:
                data = json.loads(f.read_text())
                if isinstance(data, list) and data and "clean_prompt" in data[0]:
                    s.dataset_path = f
                    console.print(
                        f"\n  [success]Dataset found: {len(data)} prompt pairs -> {f}[/success]"
                    )
                    return
            except (json.JSONDecodeError, KeyError, IndexError):
                pass
        console.print(
            "\n  [warn]No dataset file detected yet.  The agent may not have "
            "finished generating it.[/warn]"
        )


def _dataset_guided_flow(s: Session) -> None:
    """Guided builder: user provides domain/models, LLM generates facts."""
    console.print("\n  [bold]Guided Dataset Builder[/bold]\n")

    domain = Prompt.ask("  Knowledge domain [muted](e.g. cybersecurity, medicine)[/muted]")
    description = Prompt.ask("  Experiment goal [muted](one sentence)[/muted]")

    # --- Models ---
    console.print(
        "\n  [bold]Models to compare[/bold] [muted](enter empty name to stop)[/muted]"
    )
    models: list[tuple[str, str]] = list(s.models)
    while True:
        name = Prompt.ask("    Name", default="")
        if not name:
            if not models:
                console.print("    [warn]Need at least one model.[/warn]")
                continue
            break
        hf_id = Prompt.ask(f"    HuggingFace ID for [bold]{name}[/bold]")
        models.append((name, hf_id))
        console.print(f"    [success]{name} -> {hf_id}[/success]")
    s.models = models

    # --- Facts (auto-generated) ---
    num_facts = int(Prompt.ask("\n  Number of facts to generate", default="12"))

    facts: list[dict] | None = None
    with console.status(
        f"  Generating {num_facts} facts for [bold]{domain}[/bold]..."
    ):
        try:
            facts = _auto_generate_facts(s, domain, description, num_facts)
        except Exception as exc:
            console.print(f"\n  [err]Generation failed: {exc}[/err]")

    if facts:
        _show_facts_table(facts)
        if not _confirm("\n  Use these facts?", default=True):
            facts = None

    if not facts:
        console.print(
            "\n  [warn]Could not auto-generate facts.  Enter them manually.[/warn]"
        )
        facts = _manual_fact_entry()

    # --- Build dataset ---
    from neurotrace.agent_dataset import (
        DatasetSpec,
        FactSpec,
        ModelSpec,
        generate_from_spec,
    )

    spec = DatasetSpec(
        domain=domain,
        description=description,
        models=[ModelSpec(n, h) for n, h in models],
        facts=[FactSpec(**f) for f in facts],
        output_dir=str(s.output_dir),
    )

    s.ensure_output()
    s.dataset_path = s.output_dir / "dataset.json"

    with console.status("[accent]Building prompt pairs...[/accent]"):
        dataset, _config = generate_from_spec(spec, save_path=s.dataset_path)

    console.print(
        f"\n  [success]Generated {len(dataset)} prompt pairs -> {s.dataset_path}[/success]"
    )


def _manual_fact_entry() -> list[dict]:
    """Last-resort manual fact entry loop."""
    console.print(
        "\n  [muted]Enter facts manually (empty template to stop).[/muted]\n"
    )
    facts: list[dict] = []
    while True:
        template = Prompt.ask("    Template [muted](with {})[/muted]", default="")
        if not template:
            if not facts:
                console.print("    [warn]Need at least one fact.[/warn]")
                continue
            break
        clean = Prompt.ask("    Correct subject")
        corrupt = Prompt.ask("    Wrong alternative")
        target = Prompt.ask("    Target token", default=clean)
        ctx_from = Prompt.ask("    Context word to corrupt")
        ctx_to = Prompt.ask("    Replacement word")
        facts.append(
            dict(
                clean_subject=clean,
                corrupt_subject=corrupt,
                template=template,
                target=target,
                context_from=ctx_from,
                context_to=ctx_to,
            )
        )
        console.print(f"    [success]Fact #{len(facts)}: {clean} vs {corrupt}[/success]\n")
    return facts


# ---------------------------------------------------------------------------
# Trace action
# ---------------------------------------------------------------------------

def _ask_models(s: Session) -> None:
    """Prompt the user to add models to the session."""
    console.print(
        "\n  [bold]Add models[/bold] [muted](enter empty name to stop)[/muted]"
    )
    while True:
        name = Prompt.ask("    Name", default="")
        if not name:
            if not s.models:
                console.print("    [warn]Need at least one model.[/warn]")
                continue
            break
        hf_id = Prompt.ask(f"    HuggingFace ID for [bold]{name}[/bold]")
        s.models.append((name, hf_id))
        console.print(f"    [success]{name} -> {hf_id}[/success]")


def action_trace(s: Session) -> None:
    console.print()
    console.print(Rule("Causal Tracing", style="cyan"))

    # Dataset
    if s.dataset_path and s.dataset_path.exists():
        console.print(f"\n  Using dataset: [bold]{s.dataset_path}[/bold]")
    else:
        path = Prompt.ask("\n  Path to dataset JSON")
        if not Path(path).exists():
            console.print(f"  [err]File not found: {path}[/err]")
            return
        s.dataset_path = Path(path)

    # Models
    if not s.models:
        _ask_models(s)
    else:
        tbl = Table(box=None, show_header=False, padding=(0, 1))
        tbl.add_column(style="bold")
        tbl.add_column(style="muted")
        for n, h in s.models:
            tbl.add_row(n, h)
        console.print("\n  Current models:")
        console.print(tbl)
        if _confirm("\n  Add more models?", default=False):
            _ask_models(s)

    from neurotrace.dataset import load_dataset
    from neurotrace.tracer import CausalTracer, save_results

    dataset = load_dataset(s.dataset_path)
    results = []

    for name, hf_id in s.models:
        console.print(f"\n  [bold]{name}[/bold] [muted]({hf_id})[/muted]")
        with console.status(f"  Loading {name}..."):
            tracer = CausalTracer(name, hf_id, device=s.device)

        # tqdm handles per-item progress inside tracer.trace()
        result = tracer.trace(dataset)
        results.append(result)

        peak_layer, peak_val = result.peak_layer()
        r = Table(box=None, show_header=False, padding=(0, 1))
        r.add_column(style="muted", min_width=20)
        r.add_column(style="bold")
        r.add_row("Peak layer", str(peak_layer))
        r.add_row("Peak magnitude", f"{peak_val:.2e}")
        r.add_row("Clean - corrupt", f"{result.clean_minus_corrupt:+.2e}")
        console.print(r)
        tracer.release()

    s.ensure_output()
    s.results_path = s.output_dir / "trace_results.json"
    save_results(results, s.results_path)
    console.print(f"\n  [success]Results saved -> {s.results_path}[/success]")


# ---------------------------------------------------------------------------
# Chart action
# ---------------------------------------------------------------------------

def action_chart(s: Session) -> None:
    console.print()
    console.print(Rule("Chart Generation", style="cyan"))

    if s.results_path and s.results_path.exists():
        console.print(f"\n  Using results: [bold]{s.results_path}[/bold]")
    else:
        path = Prompt.ask("\n  Path to results JSON")
        if not Path(path).exists():
            console.print(f"  [err]File not found: {path}[/err]")
            return
        s.results_path = Path(path)

    from neurotrace.tracer import load_results
    from neurotrace.viz import (
        plot_comparison,
        plot_heatmap,
        plot_patching_flow,
        plot_peak_bars,
    )
    import numpy as np

    raw = load_results(s.results_path)
    s.ensure_output()
    out = s.output_dir

    first = next(iter(raw.values()))
    scores = first["mask_patch"]
    peak = int(np.argmax(scores))

    chart_jobs = [
        (
            "Mask-patch comparison",
            lambda: plot_comparison(
                raw,
                curve="mask_patch",
                title="Mask-Patch: Probability Restoration by Layer",
                save_path=out / "fig1_mask_patch.png",
            ),
        ),
        (
            "Context-patch comparison",
            lambda: plot_comparison(
                raw,
                curve="context_patch",
                title="Context-Patch: Probability Restoration by Layer",
                save_path=out / "fig2_context_patch.png",
            ),
        ),
        (
            "Patching flow diagram",
            lambda: plot_patching_flow(
                num_layers=len(scores),
                highlighted_layer=peak,
                save_path=out / "fig3_flow.png",
            ),
        ),
        (
            "Restoration heatmap",
            lambda: plot_heatmap(raw, save_path=out / "fig4_heatmap.png"),
        ),
        (
            "Peak bars",
            lambda: plot_peak_bars(raw, save_path=out / "fig5_peaks.png"),
        ),
    ]

    console.print()
    for label, job in chart_jobs:
        with console.status(f"  {label}..."):
            job()
        console.print(f"  [success]done[/success]  {label}")

    console.print(f"\n  [success]5 charts saved -> {out}/[/success]")


# ---------------------------------------------------------------------------
# Interpret action
# ---------------------------------------------------------------------------

def action_interpret(s: Session) -> None:
    console.print()
    console.print(Rule("Results Interpretation", style="cyan"))

    if s.results_path and s.results_path.exists():
        results_path = s.results_path
    else:
        path = Prompt.ask("\n  Path to results JSON")
        if not Path(path).exists():
            console.print(f"  [err]File not found: {path}[/err]")
            return
        results_path = Path(path)
        s.results_path = results_path

    from neurotrace.tracer import load_results
    import numpy as np

    raw = load_results(results_path)

    for name, data in raw.items():
        mask = data["mask_patch"]
        ctx = data["context_patch"]
        peak_layer = int(np.argmax(mask))
        peak_val = mask[peak_layer]
        ctx_max = max(ctx)
        cmc = data.get("clean_minus_corrupt", 0)
        entrenchment = "strong" if cmc < 0 else "normal"
        ctx_dep = "low" if abs(ctx_max) < abs(peak_val) * 0.01 else "moderate"

        t = Table(
            title=f"  {name}",
            box=box.SIMPLE_HEAVY,
            title_style="bold cyan",
            show_header=True,
            header_style="bold",
            padding=(0, 2),
        )
        t.add_column("Metric", style="dim")
        t.add_column("Value", style="bold")

        t.add_row("Knowledge location", f"Layer {peak_layer} / {len(mask) - 1}")
        t.add_row("Peak magnitude", f"{peak_val:.2e}")
        t.add_row("Context-patch max", f"{ctx_max:.2e}")
        t.add_row("Clean - corrupt", f"{cmc:+.2e}")
        t.add_row("Context dependency", ctx_dep)
        t.add_row("Factual entrenchment", entrenchment)

        console.print()
        console.print(t)

    console.print()


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def action_run(s: Session) -> None:
    console.print()
    console.print(
        Panel(
            "[bold]Full pipeline[/bold]: dataset -> trace -> charts -> interpret",
            border_style="cyan",
        )
    )

    # 1 ─ Dataset
    action_dataset(s)
    if not s.dataset_path or not s.dataset_path.exists():
        console.print("  [err]No dataset created. Pipeline stopped.[/err]")
        return

    # 2 ─ Trace
    action_trace(s)
    if not s.results_path or not s.results_path.exists():
        console.print("  [err]Tracing failed. Pipeline stopped.[/err]")
        return

    # 3 ─ Charts
    action_chart(s)

    # 4 ─ Interpret
    action_interpret(s)

    console.print(
        Panel(
            f"[success]Pipeline complete.[/success]\n\n"
            f"All outputs in: [bold]{s.output_dir}/[/bold]",
            border_style="green",
        )
    )


# ---------------------------------------------------------------------------
# Settings & status
# ---------------------------------------------------------------------------

def action_settings(s: Session) -> None:
    console.print()
    console.print(Rule("Settings", style="cyan"))

    new_out = Prompt.ask("\n  Output directory", default=str(s.output_dir))
    s.output_dir = Path(new_out)

    new_device = Prompt.ask(
        "  Device [muted](cpu / cuda / mps / auto)[/muted]",
        default=s.device or "auto",
    )
    s.device = None if new_device == "auto" else new_device

    if _agents_available():
        if _confirm("  Configure LLM provider?", default=s.provider is None):
            _setup_provider(s)
    else:
        console.print(
            "  [muted]LLM provider: install neurotrace[agents] to enable[/muted]"
        )

    console.print(f"\n  [success]Settings updated.[/success]")


def action_status(s: Session) -> None:
    console.print()
    console.print(Rule("Session Status", style="cyan"))

    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    t.add_column("Key", style="dim", min_width=18)
    t.add_column("Value")

    t.add_row("Output directory", f"[bold]{s.output_dir}[/bold]")
    t.add_row("Device", f"[bold]{s.device or 'auto'}[/bold]")
    t.add_row(
        "Dataset",
        f"[bold]{s.dataset_path}[/bold]"
        if s.dataset_path
        else "[muted]not set[/muted]",
    )
    t.add_row(
        "Results",
        f"[bold]{s.results_path}[/bold]"
        if s.results_path
        else "[muted]not set[/muted]",
    )
    t.add_row(
        "LLM provider",
        f"[bold]{s.provider}[/bold]"
        if s.provider
        else "[muted]not configured[/muted]",
    )
    t.add_row(
        "Agents",
        "[success]available[/success]"
        if _agents_available()
        else "[muted]not installed[/muted]",
    )

    if s.models:
        lines = ", ".join(f"[bold]{n}[/bold] [muted]({h})[/muted]" for n, h in s.models)
        t.add_row("Models", lines)
    else:
        t.add_row("Models", "[muted]none added[/muted]")

    console.print()
    console.print(t)
    console.print()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_ACTIONS: dict[str, object] = {
    "1": action_dataset,
    "dataset": action_dataset,
    "2": action_trace,
    "trace": action_trace,
    "3": action_chart,
    "charts": action_chart,
    "chart": action_chart,
    "4": action_interpret,
    "interpret": action_interpret,
    "5": action_run,
    "run": action_run,
    "6": action_settings,
    "settings": action_settings,
    "7": action_status,
    "status": action_status,
}


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    _load_env()

    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        show_banner()
        console.print("  Run [bold]neurotrace[/bold] with no arguments to start.\n")
        show_menu()
        sys.exit(0)

    show_banner()
    session = Session()

    # Ask for output directory at the start so all runs save there
    out_prompt = Prompt.ask(
        "  Output directory for this session",
        default=str(session.output_dir),
    )
    session.output_dir = Path(out_prompt)
    session.ensure_output()
    _save_env_key("NEUROTRACE_OUTPUT_DIR", str(session.output_dir))
    console.print(f"  [muted]All outputs will be saved to [bold]{session.output_dir}/[/bold][/muted]\n")

    try:
        while True:
            show_menu()
            try:
                choice = _select("What would you like to do?", MENU_CHOICES)
            except EOFError:
                break
            if choice is None:
                break

            if choice == "0":
                console.print("\n  [muted]Bye.[/muted]\n")
                break

            action = _ACTIONS.get(choice)
            if action:
                try:
                    action(session)  # type: ignore[operator]
                except KeyboardInterrupt:
                    console.print("\n  [muted]Cancelled.[/muted]")
            else:
                console.print(f"\n  [warn]Unknown command: {choice}[/warn]")
    except KeyboardInterrupt:
        console.print("\n\n  [muted]Bye.[/muted]\n")


if __name__ == "__main__":
    main()
