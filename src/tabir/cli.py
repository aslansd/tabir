from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tabir.autointerp import (
    AutoInterpBackend,
    AutoInterpEngine,
    DeterministicMockExplainer,
    OllamaExplainer,
)
from tabir.dictionary import FeatureDictionaryStore, load_cached_labels
from tabir.embeddings import (
    DeterministicMockEmbedder,
    EmbeddingBackend,
    EmbeddingGemma2Backend,
)
from tabir.evals import ScopeBenchEngine, load_tasks_jsonl
from tabir.geometry import GeometryEngine
from tabir.interventions import InterventionEngine
from tabir.logit_lens import LogitLensEngine
from tabir.patching import ActivationPatchingEngine
from tabir.router import (
    FunctionGemmaRouter,
    LabDispatcher,
    RouterBackend,
    RuleBasedMockRouter,
)
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeatureEdit,
    HookSite,
    InterventionKind,
    InterventionReport,
    InterventionSpec,
)
from tabir.server import WorkstationState, create_app
from tabir.subject import DeterministicMockSubject, HFGemmaSubject, SubjectBackend
from tabir.tracer import TraceEngine

app = typer.Typer(
    help="tabir — On-device causal mechanistic interpretability workstation for Gemma"
)
console = Console()

DEFAULT_WORKSPACE = Path("./tabir_workspace")
DEFAULT_SUBJECT_DIR = Path("./models/gemma-3-1b-pt")
DEFAULT_SAE_DIR = Path("./saes")
DEFAULT_EMBED_DIR = Path("./models/embeddinggemma-2")

DEFAULT_AUDIT_PROMPTS: tuple[str, ...] = (
    "The Eiffel Tower is located in the capital of France, Paris.",
    "Tokyo is the capital city of Japan and a major center of science.",
    "The movie was not good and the ending was terrible.",
    "Each cortical neuron integrates synaptic inputs across its dendritic tree.",
)


def _load_subject_and_sae(
    subject_backend: str,
    subject_path: Path,
    sae_path: str,
    layer: int | None,
    site: HookSite,
    device: str,
    workspace: Path = DEFAULT_WORKSPACE,
) -> tuple[SubjectBackend, JumpReLUSAE, int]:
    if subject_backend == "mock":
        subject: SubjectBackend = DeterministicMockSubject()
        resolved_layer = 3 if layer is None else layer
        if sae_path == "mock":
            sae = subject.build_mock_sae(layer=resolved_layer)
        else:
            sae = JumpReLUSAE.from_path(Path(sae_path), layer=resolved_layer, site=site)
    elif subject_backend == "gemma":
        model_src: str | Path = (
            subject_path if subject_path.exists() else str(subject_path)
        )
        subject = HFGemmaSubject(
            model_source=model_src,
            device=device,
            local_files_only=True,
        )
        if sae_path == "mock":
            console.print(
                "[red]Provide --sae <path/to/params.safetensors> when using --subject gemma.[/red]"
            )
            raise typer.Exit(code=2)
        sae = JumpReLUSAE.from_path(Path(sae_path), layer=layer, site=site)
        resolved_layer = sae.spec.layer if layer is None else layer
    else:
        console.print(f"[red]Unknown subject backend:[/red] {subject_backend}")
        raise typer.Exit(code=2)

    cached = load_cached_labels(workspace, sae.spec.sae_id)
    if cached:
        sae.feature_labels.update(cached)

    return subject, sae, resolved_layer


def _parse_positions(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _render_intervention_report(report: InterventionReport) -> None:
    edits_desc = ", ".join(
        f"#{e.feature_id}({e.kind.value}={e.value})" for e in report.spec.edits
    )
    console.print(
        Panel(
            f"[bold]Subject:[/bold] {report.subject_model} ({report.device}) | "
            f"[bold]Hook:[/bold] L{report.spec.layer}.{report.spec.site.value}\n"
            f"[bold]Edits:[/bold] {edits_desc} | "
            f"[bold]Error-Preserving:[/bold] {report.spec.preserve_error}\n"
            f"[bold]KL(base||int):[/bold] {report.kl_divergence:.4f} nats | "
            f"[bold]JS:[/bold] {report.js_divergence:.4f} | "
            f"[bold]CE:[/bold] {report.ce_loss_baseline:.3f} -> {report.ce_loss_intervened:.3f} | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}",
            title=f"tabir Causal Intervention: {report.intervention_id}",
        )
    )

    promo = Table(title="Most Promoted Next Tokens")
    promo.add_column("Token", style="green")
    promo.add_column("Base Logit", justify="right")
    promo.add_column("Int Logit", justify="right")
    promo.add_column("Delta Logit", justify="right", style="bold green")
    promo.add_column("Prob Shift", justify="right")
    for item in report.promoted_tokens[:6]:
        promo.add_row(
            repr(item.token_str),
            f"{item.baseline_logit:.3f}",
            f"{item.intervened_logit:.3f}",
            f"{item.delta_logit:+.3f}",
            f"{item.baseline_prob * 100:.2f}% -> {item.intervened_prob * 100:.2f}%",
        )
    console.print(promo)

    demo = Table(title="Most Demoted Next Tokens")
    demo.add_column("Token", style="red")
    demo.add_column("Base Logit", justify="right")
    demo.add_column("Int Logit", justify="right")
    demo.add_column("Delta Logit", justify="right", style="bold red")
    demo.add_column("Prob Shift", justify="right")
    for item in report.demoted_tokens[:6]:
        demo.add_row(
            repr(item.token_str),
            f"{item.baseline_logit:.3f}",
            f"{item.intervened_logit:.3f}",
            f"{item.delta_logit:+.3f}",
            f"{item.baseline_prob * 100:.2f}% -> {item.intervened_prob * 100:.2f}%",
        )
    console.print(demo)

    if report.baseline_completion or report.intervened_completion:
        console.print(
            Panel(
                f"[bold]Baseline:[/bold]   {report.prompt}{report.baseline_completion}\n"
                f"[bold]Intervened:[/bold] {report.prompt}{report.intervened_completion}",
                title="Greedy Rollout Comparison",
            )
        )


def _build_embedder(backend: str, model_dir: Path, dim: int) -> EmbeddingBackend:
    if backend == "mock":
        return DeterministicMockEmbedder(dim=dim)
    if backend == "embeddinggemma2":
        return EmbeddingGemma2Backend(model_source=model_dir, dim=dim, local_files_only=True)
    console.print(f"[red]Unknown embed backend:[/red] {backend} (use mock | embeddinggemma2)")
    raise typer.Exit(code=2)


def _build_explainer(backend: str, model: str, host: str) -> AutoInterpBackend:
    if backend == "mock":
        return DeterministicMockExplainer()
    if backend == "ollama":
        return OllamaExplainer(model=model, host=host)
    console.print(f"[red]Unknown explainer backend:[/red] {backend} (use mock | ollama)")
    raise typer.Exit(code=2)


def _build_router(backend: str, model: str, host: str) -> RouterBackend:
    if backend == "mock":
        return RuleBasedMockRouter()
    if backend == "functiongemma":
        return FunctionGemmaRouter(model=model, host=host)
    console.print(f"[red]Unknown router backend:[/red] {backend} (use mock | functiongemma)")
    raise typer.Exit(code=2)


def _load_prompts_file(corpus_file: Path | None) -> list[str] | None:
    if corpus_file is None:
        return None
    return [
        line.strip()
        for line in corpus_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@app.command()
def fetch_subject(
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Hugging Face Gemma 3 repo ID")
    ] = "google/gemma-3-1b-pt",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_SUBJECT_DIR,
) -> None:
    """Online provisioning: download a local Gemma 3 subject model for offline hooking."""
    from huggingface_hub import snapshot_download

    console.print(
        f"[yellow]Downloading subject model[/yellow] [cyan]{repo_id}[/cyan] -> [cyan]{out_dir}[/cyan]..."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(out_dir))
    console.print("[green]Done.[/green] Ready for offline local hooking.")


@app.command()
def fetch_sae(
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Gemma Scope 2 HF repo ID")
    ] = "google/gemma-scope-2-270m-pt",
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    layer: Annotated[int, typer.Option("--layer", "-l")] = 9,
    width: Annotated[str, typer.Option("--width")] = "16k",
    l0: Annotated[str, typer.Option("--l0")] = "medium",
    all_layers_suite: Annotated[
        bool,
        typer.Option(
            "--all-layers/--subset-layers",
            help="Use *_all folder (every layer) vs subset folder",
        ),
    ] = False,
    list_only: Annotated[
        bool,
        typer.Option("--list", help="List available SAE checkpoints in repo and exit"),
    ] = False,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_SAE_DIR,
) -> None:
    """Online provisioning: discover and download a Gemma Scope 2 JumpReLU SAE."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=repo_id))
    available_saes = sorted(
        f[: -len("/params.safetensors")]
        for f in repo_files
        if f.endswith("/params.safetensors")
    )

    if list_only:
        console.print(f"[bold]Available SAEs in {repo_id} ({len(available_saes)}):[/bold]")
        for item in available_saes:
            console.print(f"  - {item}")
        return

    folder = f"{site.value}_all" if all_layers_suite else site.value
    desired = f"{folder}/layer_{layer}_width_{width}_l0_{l0}"

    if desired not in available_saes:
        site_matches = [s for s in available_saes if s.startswith(site.value)]
        layer_matches = [s for s in site_matches if f"/layer_{layer}_" in s]
        pool = layer_matches or site_matches or available_saes
        if not pool:
            console.print(f"[red]No params.safetensors found in {repo_id}.[/red]")
            raise typer.Exit(code=2)
        chosen = pool[0]
        console.print(
            f"[yellow]Requested {desired} not in repo; using closest match:[/yellow] "
            f"[cyan]{chosen}[/cyan]"
        )
    else:
        chosen = desired

    local_repo_dir = out_dir / repo_id.replace("/", "__")
    target_dir = local_repo_dir / chosen
    target_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[yellow]Downloading Gemma Scope 2 SAE[/yellow] [cyan]{repo_id}/{chosen}[/cyan]..."
    )
    hf_hub_download(
        repo_id=repo_id,
        filename=f"{chosen}/params.safetensors",
        local_dir=str(local_repo_dir),
    )
    if f"{chosen}/config.json" in repo_files:
        hf_hub_download(
            repo_id=repo_id,
            filename=f"{chosen}/config.json",
            local_dir=str(local_repo_dir),
        )
    console.print(
        f"[green]Done.[/green] Pass [cyan]--sae {target_dir / 'params.safetensors'}[/cyan] to tabir."
    )


@app.command()
def fetch_embedder(
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Hugging Face EmbeddingGemma repo ID")
    ] = "google/embeddinggemma-300m",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_EMBED_DIR,
) -> None:
    """Online provisioning: download a local EmbeddingGemma model for offline feature search."""
    from huggingface_hub import snapshot_download

    console.print(
        f"[yellow]Downloading embedder[/yellow] [cyan]{repo_id}[/cyan] -> [cyan]{out_dir}[/cyan]..."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(out_dir))
    console.print("[green]Done.[/green] Ready for offline semantic feature search.")


@app.command()
def trace(
    prompt: Annotated[str, typer.Argument(help="Prompt to inspect through the SAE")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[
        str, typer.Option("--sae", help="mock or path to params.safetensors/.npz")
    ] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Run a hooked forward pass and decompose each token into top active SAE features."""
    subject, sae, resolved_layer = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    engine = TraceEngine(workspace_dir=workspace, subject=subject)
    bundle = engine.trace_prompt(
        prompt=prompt,
        sae=sae,
        layer=resolved_layer,
        site=site,
        top_k=top_k,
    )

    m = bundle.reconstruction_metrics
    console.print(
        Panel(
            f"[bold]Subject:[/bold] {bundle.subject_model} ({bundle.device}) | "
            f"[bold]Hook:[/bold] L{bundle.layer}.{bundle.site.value}\n"
            f"[bold]SAE:[/bold] {bundle.sae_spec.sae_id} (d_model={bundle.d_model}, "
            f"d_sae={bundle.sae_spec.d_sae})\n"
            f"[bold]Mean L0:[/bold] {m.get('mean_l0')} | "
            f"[bold]R²:[/bold] {m.get('explained_variance_r2')} | "
            f"[bold]Cosine:[/bold] {m.get('mean_cosine_similarity')} | "
            f"[bold]daftar:[/bold] {bundle.daftar_run_id}",
            title=f"tabir Trace: {bundle.trace_id}",
        )
    )

    table = Table(title="Token-Level Sparse Features")
    table.add_column("Pos", justify="right")
    table.add_column("Token", style="cyan")
    table.add_column("L0", justify="right")
    table.add_column("R²", justify="right")
    table.add_column("Top Active SAE Features")
    for tok in bundle.tokens:
        feat_str = ", ".join(
            f"#{f.feature_id}"
            + (f"({f.label})" if f.label else "")
            + f":{f.activation:.2f}"
            for f in tok.top_features
        )
        table.add_row(
            str(tok.position),
            repr(tok.token_str),
            str(tok.l0),
            f"{tok.reconstruction_r2:.3f}",
            feat_str or "—",
        )
    console.print(table)

    nt = Table(title="Top Next-Token Predictions")
    nt.add_column("Rank", justify="right")
    nt.add_column("Token", style="green")
    nt.add_column("Logit", justify="right")
    nt.add_column("Prob", justify="right")
    for rank, item in enumerate(bundle.top_next_tokens[:6], start=1):
        nt.add_row(str(rank), repr(item.token_str), f"{item.logit:.3f}", f"{item.prob * 100:.2f}%")
    console.print(nt)


@app.command()
def reconstruct_audit(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[
        str, typer.Option("--sae", help="mock or path to params.safetensors/.npz")
    ] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Measure SAE sparsity (L0), explained variance (R²), and CE loss recovered."""
    subject, sae, resolved_layer = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    engine = TraceEngine(workspace_dir=workspace, subject=subject)
    report = engine.audit_reconstruction(
        prompts=list(DEFAULT_AUDIT_PROMPTS),
        sae=sae,
        layer=resolved_layer,
        site=site,
    )

    table = Table(title=f"SAE Reconstruction Fidelity Audit ({report.audit_id})")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Subject Model", report.subject_model)
    table.add_row("SAE Checkpoint", report.sae_spec.sae_id)
    table.add_row("Tokens Audited", str(report.total_tokens))
    table.add_row("Mean L0 (Active Latents / Token)", f"{report.mean_l0:.2f}")
    table.add_row("Explained Variance (R²)", f"{report.explained_variance_r2:.4f}")
    table.add_row("Mean Cosine Similarity", f"{report.mean_cosine_similarity:.4f}")
    table.add_row("Clean CE Loss (nats)", f"{report.ce_loss_clean:.4f}")
    table.add_row("SAE Reconstructed CE Loss", f"{report.ce_loss_reconstructed:.4f}")
    table.add_row("Zero-Ablation CE Loss", f"{report.ce_loss_zero_ablation:.4f}")
    table.add_row("CE Loss Recovered", f"{report.ce_loss_recovered * 100:.2f}%")
    table.add_row("daftar Run ID", str(report.daftar_run_id))
    console.print(table)


@app.command()
def steer(
    prompt: Annotated[str, typer.Argument(help="Prompt to steer")],
    feature: Annotated[list[int], typer.Option("--feature", "-f", help="SAE feature ID(s)")],
    value: Annotated[float, typer.Option("--value", "-v", help="Clamp, additive, or scale value")] = 5.0,
    mode: Annotated[
        str, typer.Option("--mode", help="add | clamp | scale")
    ] = "add",
    positions: Annotated[
        str | None, typer.Option("--positions", help="Comma-separated token positions (e.g. -1)")
    ] = None,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 0,
    preserve_error: Annotated[
        bool, typer.Option("--preserve-error/--raw-decode")
    ] = True,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Clamp, additively steer, or scale sparse SAE feature(s) and measure causal shifts."""
    kind_map = {
        "add": InterventionKind.ADD,
        "clamp": InterventionKind.CLAMP,
        "scale": InterventionKind.SCALE,
    }
    if mode not in kind_map:
        console.print(f"[red]Unsupported steer mode:[/red] {mode} (use add | clamp | scale)")
        raise typer.Exit(code=2)

    subject, sae, resolved_layer = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    pos_list = _parse_positions(positions)
    spec = InterventionSpec(
        layer=resolved_layer,
        site=site,
        edits=[
            FeatureEdit(feature_id=fid, kind=kind_map[mode], value=value, positions=pos_list)
            for fid in feature
        ],
        preserve_error=preserve_error,
    )
    engine = InterventionEngine(workspace_dir=workspace, subject=subject)
    report = engine.run_intervention(
        prompt=prompt,
        sae=sae,
        spec=spec,
        max_new_tokens=max_new_tokens,
    )
    _render_intervention_report(report)


@app.command()
def ablate(
    prompt: Annotated[str, typer.Argument(help="Prompt on which to ablate SAE feature(s)")],
    feature: Annotated[list[int], typer.Option("--feature", "-f", help="SAE feature ID(s)")],
    mode: Annotated[str, typer.Option("--mode", help="zero | mean")] = "zero",
    positions: Annotated[
        str | None, typer.Option("--positions", help="Comma-separated token positions")
    ] = None,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Zero- or mean-ablate sparse SAE feature(s) to test causal necessity."""
    if mode not in ("zero", "mean"):
        console.print(f"[red]Unsupported ablate mode:[/red] {mode} (use zero | mean)")
        raise typer.Exit(code=2)

    kind = InterventionKind.ABLATE_ZERO if mode == "zero" else InterventionKind.ABLATE_MEAN
    subject, sae, resolved_layer = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    pos_list = _parse_positions(positions)
    spec = InterventionSpec(
        layer=resolved_layer,
        site=site,
        edits=[
            FeatureEdit(feature_id=fid, kind=kind, value=0.0, positions=pos_list)
            for fid in feature
        ],
        preserve_error=True,
    )
    engine = InterventionEngine(workspace_dir=workspace, subject=subject)
    report = engine.run_intervention(
        prompt=prompt,
        sae=sae,
        spec=spec,
        max_new_tokens=max_new_tokens,
    )
    _render_intervention_report(report)


@app.command()
def logit_lens(
    prompt: Annotated[str, typer.Argument(help="Prompt to project across all layers")],
    target: Annotated[str | None, typer.Option("--target", "-t")] = None,
    position: Annotated[int, typer.Option("--pos", "-p")] = -1,
    feature: Annotated[int | None, typer.Option("--feature", "-f")] = None,
    value: Annotated[float, typer.Option("--value", "-v")] = 0.0,
    mode: Annotated[str, typer.Option("--mode", help="add | clamp | ablate_zero")] = "add",
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Inspect layer-by-layer Logit Lens predictions (optionally comparing a steered pass)."""
    if feature is not None:
        subject, sae, resolved_layer = _load_subject_and_sae(
            subject_backend=subject_backend,
            subject_path=subject_path,
            sae_path=sae_path,
            layer=layer,
            site=HookSite.RESID_POST,
            device=device,
            workspace=workspace,
        )
        kind = InterventionKind(mode)
        spec: InterventionSpec | None = InterventionSpec(
            layer=resolved_layer,
            site=HookSite.RESID_POST,
            edits=[FeatureEdit(feature_id=feature, kind=kind, value=value)],
        )
    else:
        sae = None
        spec = None
        if subject_backend == "mock":
            subject = DeterministicMockSubject()
        elif subject_backend == "gemma":
            subject = HFGemmaSubject(
                model_source=subject_path if subject_path.exists() else str(subject_path),
                device=device,
                local_files_only=True,
            )
        else:
            console.print(f"[red]Unknown subject backend:[/red] {subject_backend}")
            raise typer.Exit(code=2)

    engine = LogitLensEngine(workspace_dir=workspace, subject=subject)
    report = engine.inspect(
        prompt=prompt,
        position=position,
        target_token=target,
        sae=sae,
        intervention=spec,
    )

    table = Table(
        title=(
            f"Logit Lens ({report.lens_id}) — pos {report.position} "
            f"{report.token_str!r} | daftar={report.daftar_run_id}"
        )
    )
    table.add_column("Layer", justify="right", style="bold")
    table.add_column("Top-1 Token", style="cyan")
    table.add_column("Top-1 Prob", justify="right")
    table.add_column("Entropy", justify="right")
    if report.target_token is not None:
        table.add_column(f"P({report.target_token!r})", justify="right", style="green")
        table.add_column("Rank", justify="right")
        if report.baseline_layers is not None:
            table.add_column("Base P -> Int P", justify="right", style="yellow")

    for idx, entry in enumerate(report.layers):
        top1 = entry.top_tokens[0]
        row = [
            str(entry.layer),
            repr(top1.token_str),
            f"{top1.prob * 100:.2f}%",
            f"{entry.entropy:.2f}",
        ]
        if report.target_token is not None:
            t_prob = entry.target_token_prob or 0.0
            row.append(f"{t_prob * 100:.2f}%")
            row.append(str(entry.target_token_rank))
            if report.baseline_layers is not None:
                b_prob = report.baseline_layers[idx].target_token_prob or 0.0
                row.append(f"{b_prob * 100:.2f}% -> {t_prob * 100:.2f}%")
        table.add_row(*row)
    console.print(table)


@app.command()
def patch(
    clean: Annotated[str, typer.Option("--clean", help="Clean prompt favoring --target")],
    corrupt: Annotated[str, typer.Option("--corrupt", help="Corrupted prompt favoring --foil")],
    target: Annotated[str, typer.Option("--target", "-t", help="Target token string")],
    foil: Annotated[str, typer.Option("--foil", help="Foil token string")],
    mode: Annotated[str, typer.Option("--mode", help="denoising | noising")] = "denoising",
    with_sae: Annotated[
        bool, typer.Option("--with-sae/--grid-only", help="Also rank single-latent SAE patches")
    ] = False,
    top_k_features: Annotated[int, typer.Option("--top-k-features")] = 8,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[
        str, typer.Option("--subject", help="mock | gemma")
    ] = "mock",
    subject_path: Annotated[
        Path, typer.Option("--subject-path")
    ] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Run clean-vs-corrupted activation patching across layers, tokens, and SAE latents."""
    if mode not in ("denoising", "noising"):
        console.print(f"[red]Unsupported patch mode:[/red] {mode} (use denoising | noising)")
        raise typer.Exit(code=2)

    if with_sae:
        subject, sae, _ = _load_subject_and_sae(
            subject_backend=subject_backend,
            subject_path=subject_path,
            sae_path=sae_path,
            layer=layer,
            site=site,
            device=device,
            workspace=workspace,
        )
    else:
        sae = None
        if subject_backend == "mock":
            subject = DeterministicMockSubject()
        elif subject_backend == "gemma":
            subject = HFGemmaSubject(
                model_source=subject_path if subject_path.exists() else str(subject_path),
                device=device,
                local_files_only=True,
            )
        else:
            console.print(f"[red]Unknown subject backend:[/red] {subject_backend}")
            raise typer.Exit(code=2)

    engine = ActivationPatchingEngine(workspace_dir=workspace, subject=subject)
    report = engine.patch_grid(
        clean_prompt=clean,
        corrupted_prompt=corrupt,
        target_token=target,
        foil_token=foil,
        site=site,
        mode=mode,  # type: ignore[arg-type]
        sae=sae,
        top_k_features=top_k_features,
    )

    console.print(
        Panel(
            f"[bold]Mode:[/bold] {report.mode} | [bold]Site:[/bold] {report.site.value} | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}\n"
            f"[bold]Target vs Foil:[/bold] {report.target_token!r} vs {report.foil_token!r}\n"
            f"[bold]Clean Logit Diff:[/bold] {report.clean_logit_diff:+.3f} | "
            f"[bold]Corrupted Logit Diff:[/bold] {report.corrupted_logit_diff:+.3f}",
            title=f"tabir Activation Patching: {report.patch_id}",
        )
    )

    ranked_cells = sorted(report.grid, key=lambda c: c.recovery, reverse=True)[:10]
    ctable = Table(title="Top Causal (Layer, Position) Patch Locations")
    ctable.add_column("Rank", justify="right")
    ctable.add_column("Layer", justify="right", style="bold")
    ctable.add_column("Pos", justify="right")
    ctable.add_column("Token", style="cyan")
    ctable.add_column("Patched Diff", justify="right")
    ctable.add_column("Recovery", justify="right", style="green")
    for rank, cell in enumerate(ranked_cells, start=1):
        ctable.add_row(
            str(rank),
            str(cell.layer),
            str(cell.position),
            repr(cell.token_str),
            f"{cell.logit_diff:+.3f}",
            f"{cell.recovery * 100:+.1f}%",
        )
    console.print(ctable)

    if report.top_sae_features:
        ftable = Table(title=f"Top Causal SAE Latents (L{report.sae_layer})")
        ftable.add_column("Feature", style="bold")
        ftable.add_column("Label")
        ftable.add_column("Max |Δact|", justify="right")
        ftable.add_column("Patched Diff", justify="right")
        ftable.add_column("Recovery", justify="right", style="green")
        for feat in report.top_sae_features:
            ftable.add_row(
                f"#{feat.feature_id}",
                feat.label or "—",
                f"{feat.max_abs_act_diff:.3f}",
                f"{feat.logit_diff:+.3f}",
                f"{feat.recovery * 100:+.1f}%",
            )
        console.print(ftable)


@app.command()
def index_features(
    top_n: Annotated[int, typer.Option("--top-n", help="Top active features to scan and index")] = 24,
    corpus_file: Annotated[Path | None, typer.Option("--corpus-file")] = None,
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="mock | embeddinggemma2")
    ] = "mock",
    embed_model_dir: Annotated[Path, typer.Option("--embed-model-dir")] = DEFAULT_EMBED_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Scan a local corpus and index top SAE features into the local LanceDB dictionary."""
    subject, sae, _ = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    embedder = _build_embedder(embed_backend, model_dir=embed_model_dir, dim=dim)
    store = FeatureDictionaryStore(workspace_dir=workspace, dim=dim)
    scanner = AutoInterpEngine(
        workspace_dir=workspace,
        subject=subject,
        explainer=DeterministicMockExplainer(),
    )
    records = scanner.scan_corpus(
        sae=sae,
        prompts=_load_prompts_file(corpus_file),
        top_n_features=top_n,
    )
    n_upserted, run_id = store.upsert_records(records, embedder=embedder)
    console.print(
        Panel(
            f"[bold]SAE:[/bold] {sae.spec.sae_id} (L{sae.spec.layer}.{sae.spec.site.value})\n"
            f"[bold]Embedder:[/bold] {embedder.model_id} ({dim}-d)\n"
            f"[bold]Features Upserted:[/bold] {n_upserted} | "
            f"[bold]Total Indexed:[/bold] {store.count_rows()} | "
            f"[bold]daftar:[/bold] {run_id}",
            title="tabir Semantic Feature Dictionary Indexed",
        )
    )


@app.command()
def autointerp(
    feature: Annotated[
        list[int] | None, typer.Option("--feature", "-f", help="Specific SAE feature ID(s)")
    ] = None,
    top_n: Annotated[int, typer.Option("--top-n")] = 6,
    corpus_file: Annotated[Path | None, typer.Option("--corpus-file")] = None,
    explainer_backend: Annotated[
        str, typer.Option("--explainer", help="mock | ollama")
    ] = "mock",
    explainer_model: Annotated[str, typer.Option("--explainer-model")] = "gemma3:4b",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    index: Annotated[bool, typer.Option("--index/--no-index")] = True,
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="mock | embeddinggemma2")
    ] = "mock",
    embed_model_dir: Annotated[Path, typer.Option("--embed-model-dir")] = DEFAULT_EMBED_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Generate local auto-interp labels from max-activating contexts + decoder projections."""
    subject, sae, _ = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    explainer = _build_explainer(explainer_backend, explainer_model, ollama_host)
    store = FeatureDictionaryStore(workspace_dir=workspace, dim=dim) if index else None
    embedder = (
        _build_embedder(embed_backend, model_dir=embed_model_dir, dim=dim) if index else None
    )

    engine = AutoInterpEngine(workspace_dir=workspace, subject=subject, explainer=explainer)
    report = engine.explain_features(
        sae=sae,
        prompts=_load_prompts_file(corpus_file),
        feature_ids=feature,
        top_n_features=top_n,
        store=store,
        embedder=embedder,
    )

    table = Table(
        title=(
            f"tabir Auto-Interp ({report.autointerp_id}) | "
            f"{report.explainer_model} | daftar={report.daftar_run_id}"
        )
    )
    table.add_column("Feature", style="bold")
    table.add_column("Label", style="cyan")
    table.add_column("Conf")
    table.add_column("Max Act", justify="right")
    table.add_column("Promoted Tokens", style="green")
    table.add_column("Description")
    for rec in report.records:
        table.add_row(
            f"#{rec.feature_id}",
            rec.label,
            rec.confidence,
            f"{rec.max_activation:.2f}",
            ", ".join(repr(t) for t in rec.top_promoted_tokens[:4]),
            rec.description,
        )
    console.print(table)


@app.command()
def search_features(
    query: Annotated[str | None, typer.Argument(help="Concept query string")] = None,
    similar_to: Annotated[
        int | None, typer.Option("--similar-to", help="Find features similar to feature_id")
    ] = None,
    sae_id: Annotated[str | None, typer.Option("--sae-id")] = None,
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 8,
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="mock | embeddinggemma2")
    ] = "mock",
    embed_model_dir: Annotated[Path, typer.Option("--embed-model-dir")] = DEFAULT_EMBED_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Search the local LanceDB feature dictionary by concept or neighbor feature ID."""
    store = FeatureDictionaryStore(workspace_dir=workspace, dim=dim)
    if similar_to is not None:
        if not sae_id:
            console.print("[red]Provide --sae-id when using --similar-to.[/red]")
            raise typer.Exit(code=2)
        hits = store.search_similar_feature(sae_id=sae_id, feature_id=similar_to, limit=limit)
        title = f"Features Similar to {sae_id}:#{similar_to}"
    else:
        if not query:
            console.print("[red]Provide a query string or --similar-to <feature_id>.[/red]")
            raise typer.Exit(code=2)
        embedder = _build_embedder(embed_backend, model_dir=embed_model_dir, dim=dim)
        hits = store.search_text(
            query=query,
            embedder=embedder,
            limit=limit,
            sae_id=sae_id,
            layer=layer,
        )
        title = f"Semantic Feature Search: {query!r}"

    table = Table(title=title)
    table.add_column("Score", justify="right", style="green")
    table.add_column("Feature", style="bold")
    table.add_column("Layer", justify="right")
    table.add_column("Label", style="cyan")
    table.add_column("Max Act", justify="right")
    table.add_column("Description")
    for h in hits:
        table.add_row(
            f"{h.score:.4f}",
            f"#{h.feature_id}",
            f"L{h.layer}",
            h.label,
            f"{h.max_activation:.2f}",
            h.description,
        )
    console.print(table)


@app.command()
def ask(
    request: Annotated[str, typer.Argument(help="Natural-language interpretability command")],
    router_backend: Annotated[
        str, typer.Option("--router", help="mock | functiongemma")
    ] = "mock",
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="mock | embeddinggemma2")
    ] = "mock",
    embed_model_dir: Annotated[Path, typer.Option("--embed-model-dir")] = DEFAULT_EMBED_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Dispatch a natural-language lab command through FunctionGemma into validated tools."""
    subject, sae, _ = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    router = _build_router(router_backend, router_model, ollama_host)

    store: FeatureDictionaryStore | None = None
    embedder: EmbeddingBackend | None = None
    with suppress(ImportError):
        store = FeatureDictionaryStore(workspace_dir=workspace, dim=dim)
        embedder = _build_embedder(embed_backend, model_dir=embed_model_dir, dim=dim)

    dispatcher = LabDispatcher(
        workspace_dir=workspace,
        subject=subject,
        sae=sae,
        router=router,
        store=store,
        embedder=embedder,
    )
    res = dispatcher.handle_request(request)
    console.print(
        Panel(
            f"[bold]Router:[/bold] {res.router_model} | "
            f"[bold]Tool:[/bold] [cyan]{res.tool_name}[/cyan]\n"
            f"[bold]Arguments:[/bold] {json.dumps(res.arguments)}\n"
            f"[bold]daftar:[/bold] {res.daftar_run_id}",
            title=f"tabir Lab Dispatch: {res.dispatch_id}",
        )
    )
    summary_keys = {
        k: v
        for k, v in res.output.items()
        if k
        in (
            "trace_id",
            "intervention_id",
            "lens_id",
            "patch_id",
            "kl_divergence",
            "clean_logit_diff",
            "corrupted_logit_diff",
            "query",
            "hits",
            "promoted_tokens",
        )
    }
    console.print_json(data=summary_keys or res.output)
    
    
@app.command()
def geometry(
    feature: Annotated[
        int | None, typer.Option("--feature", "-f", help="Optional SAE feature to steer for CKA drift")
    ] = None,
    value: Annotated[float, typer.Option("--value", "-v")] = 5.0,
    with_sae: Annotated[
        bool, typer.Option("--with-sae/--model-only", help="Compute SAE polysemanticity metrics")
    ] = True,
    top_n: Annotated[int, typer.Option("--top-n")] = 6,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
    mode: Annotated[
        str, typer.Option("--mode", help="add | clamp | scale | ablate_zero")
    ] = "scale",
) -> None:
    """Compute layer-wise Participation Ratio, Linear CKA, steered drift, and SAE polysemanticity."""
    if with_sae or feature is not None:
        subject, sae, resolved_layer = _load_subject_and_sae(
            subject_backend=subject_backend,
            subject_path=subject_path,
            sae_path=sae_path,
            layer=layer,
            site=site,
            device=device,
            workspace=workspace,
        )
    else:
        sae = None
        resolved_layer = 0
        if subject_backend == "mock":
            subject = DeterministicMockSubject()
        elif subject_backend == "gemma":
            subject = HFGemmaSubject(
                model_source=subject_path if subject_path.exists() else str(subject_path),
                device=device,
                local_files_only=True,
            )
        else:
            console.print(f"[red]Unknown subject backend:[/red] {subject_backend}")
            raise typer.Exit(code=2)

    spec: InterventionSpec | None = None
    if feature is not None:
        spec = InterventionSpec(
            layer=resolved_layer,
            site=site,
            edits=[FeatureEdit(feature_id=feature, kind=InterventionKind(mode), value=value)],
            preserve_error=True,
        )

    engine = GeometryEngine(workspace_dir=workspace, subject=subject)
    report = engine.analyze(sae=sae, intervention=spec, top_n_features=top_n)

    console.print(
        Panel(
            f"[bold]Subject:[/bold] {report.subject_model} ({report.n_layers} layers) | "
            f"[bold]Tokens:[/bold] {report.total_tokens} across {len(report.domains)} domains\n"
            f"[bold]L0 -> L{report.n_layers - 1} CKA:[/bold] {report.layer_cka_matrix[0][-1]:.4f} | "
            f"[bold]Mean Domain Entropy:[/bold] {report.mean_domain_entropy} | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}",
            title=f"tabir Representation Geometry: {report.geometry_id}",
        )
    )

    ltable = Table(title="Layer-Wise Geometry Profile")
    ltable.add_column("Layer", justify="right", style="bold")
    ltable.add_column("Participation Ratio", justify="right", style="cyan")
    ltable.add_column("CKA vs L0", justify="right")
    ltable.add_column(f"CKA vs L{report.n_layers - 1}", justify="right")
    if report.steered_cka_by_layer is not None:
        ltable.add_column("Baseline vs Steered CKA", justify="right", style="yellow")

    for l_idx in range(report.n_layers):
        row = [
            str(l_idx),
            f"{report.layer_participation_ratios[l_idx]:.2f}",
            f"{report.layer_cka_matrix[0][l_idx]:.4f}",
            f"{report.layer_cka_matrix[l_idx][-1]:.4f}",
        ]
        if report.steered_cka_by_layer is not None:
            row.append(f"{report.steered_cka_by_layer[l_idx]:.4f}")
        ltable.add_row(*row)
    console.print(ltable)

    if report.monosemantic_features:
        mtable = Table(title="Most Monosemantic Active SAE Features (Lowest Domain Entropy)")
        mtable.add_column("Feature", style="bold")
        mtable.add_column("Label", style="cyan")
        mtable.add_column("Dominant Domain")
        mtable.add_column("Domain Entropy", justify="right", style="green")
        mtable.add_column("Freq", justify="right")
        mtable.add_column("Co-Active", justify="right")
        for feat in report.monosemantic_features:
            mtable.add_row(
                f"#{feat.feature_id}",
                feat.label or "—",
                feat.dominant_domain,
                f"{feat.domain_entropy:.4f}",
                f"{feat.activation_frequency * 100:.1f}%",
                f"{feat.mean_coactivations:.1f}",
            )
        console.print(mtable)


@app.command(name="eval")
def run_scopebench(
    suite_file: Annotated[
        Path | None, typer.Option("--suite-file", help="Optional custom JSONL task suite")
    ] = None,
    candidate_pool: Annotated[int, typer.Option("--candidate-pool")] = 5,
    with_geometry: Annotated[bool, typer.Option("--with-geometry/--no-geometry")] = True,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Run the ScopeBench 4-axis causal faithfulness benchmark and save JSON/Markdown scorecards."""
    subject, sae, _ = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    custom_tasks = load_tasks_jsonl(suite_file) if suite_file is not None else None
    engine = ScopeBenchEngine(workspace_dir=workspace, subject=subject)
    scorecard = engine.run_benchmark(
        sae=sae,
        tasks=custom_tasks,
        candidate_pool=candidate_pool,
        include_geometry=with_geometry,
    )

    summary = Table(
        title=(
            f"ScopeBench 4-Axis Scorecard ({scorecard.eval_id}) | "
            f"{scorecard.sae_spec.sae_id} | daftar={scorecard.daftar_run_id}"
        )
    )
    summary.add_column("Axis / Metric", style="bold")
    summary.add_column("Score", justify="right")
    summary.add_row("1. Causal Necessity", f"{scorecard.mean_necessity * 100:.1f}%")
    summary.add_row("2. Causal Sufficiency", f"{scorecard.mean_sufficiency * 100:.1f}%")
    summary.add_row("3. Selectivity (exp(-Control KL))", f"{scorecard.mean_selectivity * 100:.1f}%")
    summary.add_row("   Mean Control KL (nats)", f"{scorecard.mean_control_kl:.4f}")
    summary.add_row("4. CE Loss Recovered", f"{scorecard.ce_loss_recovered * 100:.2f}%")
    summary.add_row("   Explained Variance (R²)", f"{scorecard.explained_variance_r2:.4f}")
    summary.add_row("   Mean L0 Sparsity", f"{scorecard.mean_l0:.2f}")
    summary.add_row("Composite Causal Faithfulness", f"{scorecard.composite_faithfulness * 100:.1f}%")
    if scorecard.mean_participation_ratio is not None:
        summary.add_row("Mean Participation Ratio", f"{scorecard.mean_participation_ratio:.2f}")
    if scorecard.mean_domain_entropy is not None:
        summary.add_row("Mean SAE Domain Entropy", f"{scorecard.mean_domain_entropy:.4f}")
    console.print(summary)

    tasks_tbl = Table(title="Per-Task Causal Faithfulness Breakdown")
    tasks_tbl.add_column("Task", style="cyan")
    tasks_tbl.add_column("Category")
    tasks_tbl.add_column("Feature", style="bold")
    tasks_tbl.add_column("Necessity", justify="right")
    tasks_tbl.add_column("Sufficiency", justify="right")
    tasks_tbl.add_column("Control KL", justify="right")
    tasks_tbl.add_column("Selectivity", justify="right", style="green")
    for t in scorecard.task_results:
        feat = f"#{t.selected_feature_id}" + (
            f"({t.selected_feature_label})" if t.selected_feature_label else ""
        )
        tasks_tbl.add_row(
            t.task_id,
            t.category,
            feat,
            f"{t.necessity * 100:+.1f}%",
            f"{t.sufficiency * 100:+.1f}%",
            f"{t.control_kl:.4f}",
            f"{t.selectivity * 100:.1f}%",
        )
    console.print(tasks_tbl)
    

@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8765,
    router_backend: Annotated[
        str, typer.Option("--router", help="mock | functiongemma")
    ] = "mock",
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="mock | embeddinggemma2")
    ] = "mock",
    embed_model_dir: Annotated[Path, typer.Option("--embed-model-dir")] = DEFAULT_EMBED_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    subject_backend: Annotated[str, typer.Option("--subject", help="mock | gemma")] = "mock",
    subject_path: Annotated[Path, typer.Option("--subject-path")] = DEFAULT_SUBJECT_DIR,
    sae_path: Annotated[str, typer.Option("--sae")] = "mock",
    layer: Annotated[int | None, typer.Option("--layer", "-l")] = None,
    site: Annotated[HookSite, typer.Option("--site")] = HookSite.RESID_POST,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Launch the localhost FastAPI server and zero-CDN interactive workstation UI."""
    try:
        import uvicorn
    except ImportError as exc:
        console.print(
            '[red]uvicorn and fastapi are required. Install with: uv sync --extra api[/red]'
        )
        raise typer.Exit(code=2) from exc

    subject, sae, resolved_layer = _load_subject_and_sae(
        subject_backend=subject_backend,
        subject_path=subject_path,
        sae_path=sae_path,
        layer=layer,
        site=site,
        device=device,
        workspace=workspace,
    )
    router = _build_router(router_backend, router_model, ollama_host)

    store: FeatureDictionaryStore | None = None
    embedder: EmbeddingBackend | None = None
    with suppress(ImportError):
        store = FeatureDictionaryStore(workspace_dir=workspace, dim=dim)
        embedder = _build_embedder(embed_backend, model_dir=embed_model_dir, dim=dim)

    state = WorkstationState(
        workspace_dir=workspace,
        subject=subject,
        sae=sae,
        layer=resolved_layer,
        site=site,
        embedder=embedder,
        store=store,
        router=router,
    )
    fastapi_app = create_app(state)
    console.print(
        Panel(
            f"[bold]URL:[/bold] [cyan]http://{host}:{port}[/cyan]\n"
            f"[bold]Subject:[/bold] {subject.model_id} ({subject.device}) | "
            f"[bold]SAE:[/bold] {sae.spec.sae_id} (L{resolved_layer}.{site.value})\n"
            f"[bold]Router:[/bold] {router.model_id} | "
            f"[bold]Workspace:[/bold] {workspace}",
            title="tabir Interactive Workstation Running",
        )
    )
    uvicorn.run(fastapi_app, host=host, port=port)