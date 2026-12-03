from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class HookSite(StrEnum):
    """Supported transformer hook points matching Gemma Scope 2 releases."""

    RESID_POST = "resid_post"
    ATTN_OUT = "attn_out"
    MLP_OUT = "mlp_out"


class InterventionKind(StrEnum):
    """Causal edit operations applied to sparse SAE latents."""

    CLAMP = "clamp"
    ADD = "add"
    SCALE = "scale"
    ABLATE_ZERO = "ablate_zero"
    ABLATE_MEAN = "ablate_mean"


class SAECheckpointSpec(BaseModel):
    """Metadata uniquely identifying a JumpReLU SAE checkpoint."""

    sae_id: str
    repo_id: str
    site: HookSite = HookSite.RESID_POST
    layer: int
    width_tag: str
    l0_tag: str
    d_model: int
    d_sae: int
    sha256: str
    local_path: str | None = None


class FeatureActivation(BaseModel):
    """One active sparse latent at a single token position."""

    feature_id: int
    activation: float
    decoder_norm: float | None = None
    label: str | None = None


class TokenFeatureSlice(BaseModel):
    """Sparse feature decomposition for one token position."""

    position: int
    token_id: int
    token_str: str
    l0: int
    activation_norm: float
    reconstruction_r2: float
    top_features: list[FeatureActivation] = Field(default_factory=list)


class TokenLogit(BaseModel):
    """One candidate next token from the model's unembedding logits."""

    token_id: int
    token_str: str
    logit: float
    prob: float


class TraceBundle(BaseModel):
    """Saved, provenance-tracked SAE trace of one prompt on a subject model."""

    trace_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    prompt: str
    subject_model: str
    device: str
    n_layers: int
    d_model: int
    layer: int
    site: HookSite = HookSite.RESID_POST
    sae_spec: SAECheckpointSpec
    tokens: list[TokenFeatureSlice] = Field(default_factory=list)
    top_next_tokens: list[TokenLogit] = Field(default_factory=list)
    reconstruction_metrics: dict[str, float] = Field(default_factory=dict)
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "traces"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.trace_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class ReconstructionAuditReport(BaseModel):
    """Multi-prompt SAE reconstruction and CE-recovery fidelity scorecard."""

    audit_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    subject_model: str
    layer: int
    site: HookSite = HookSite.RESID_POST
    sae_spec: SAECheckpointSpec
    n_prompts: int
    total_tokens: int
    mean_l0: float
    explained_variance_r2: float
    mean_cosine_similarity: float
    ce_loss_clean: float
    ce_loss_reconstructed: float
    ce_loss_zero_ablation: float
    ce_loss_recovered: float
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "audits"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.audit_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class FeatureEdit(BaseModel):
    """Single sparse latent intervention instruction."""

    feature_id: int = Field(..., ge=0)
    kind: InterventionKind
    value: float = 0.0
    positions: list[int] | None = None


class InterventionSpec(BaseModel):
    """Composable set of SAE latent edits applied at one hook point."""

    layer: int = Field(..., ge=0)
    site: HookSite = HookSite.RESID_POST
    edits: list[FeatureEdit] = Field(..., min_length=1)
    preserve_error: bool = True
    apply_to_bos: bool = False


class TokenDelta(BaseModel):
    """Logit and probability shift for a single vocabulary token under intervention."""

    token_id: int
    token_str: str
    baseline_logit: float
    intervened_logit: float
    delta_logit: float
    baseline_prob: float
    intervened_prob: float
    delta_prob: float


class InterventionReport(BaseModel):
    """Saved causal intervention outcome with logit shifts, KL divergence, and rollouts."""

    intervention_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    prompt: str
    subject_model: str
    device: str
    sae_spec: SAECheckpointSpec
    spec: InterventionSpec
    baseline_top_tokens: list[TokenLogit] = Field(default_factory=list)
    intervened_top_tokens: list[TokenLogit] = Field(default_factory=list)
    promoted_tokens: list[TokenDelta] = Field(default_factory=list)
    demoted_tokens: list[TokenDelta] = Field(default_factory=list)
    kl_divergence: float
    js_divergence: float
    ce_loss_baseline: float
    ce_loss_intervened: float
    baseline_completion: str = ""
    intervened_completion: str = ""
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "interventions"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.intervention_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class LogitLensLayerEntry(BaseModel):
    """Unembedded prediction snapshot at one transformer layer."""

    layer: int
    top_tokens: list[TokenLogit] = Field(default_factory=list)
    target_token_logit: float | None = None
    target_token_prob: float | None = None
    target_token_rank: int | None = None
    entropy: float


class LogitLensReport(BaseModel):
    """Layer-by-layer residual stream unembedding trajectory (optionally steered)."""

    lens_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    prompt: str
    subject_model: str
    position: int
    token_str: str
    target_token: str | None = None
    target_token_id: int | None = None
    intervention_spec: InterventionSpec | None = None
    layers: list[LogitLensLayerEntry] = Field(default_factory=list)
    baseline_layers: list[LogitLensLayerEntry] | None = None
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "logit_lens"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.lens_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class PatchCell(BaseModel):
    """One (layer, token_position) cell in an activation patching grid."""

    layer: int
    position: int
    token_str: str
    logit_diff: float
    recovery: float


class FeaturePatchResult(BaseModel):
    """Causal recovery measured by patching a single sparse SAE latent."""

    feature_id: int
    label: str | None = None
    max_abs_act_diff: float
    logit_diff: float
    recovery: float


class PatchingGridReport(BaseModel):
    """Denoising or noising activation patching localization report."""

    patch_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    subject_model: str
    clean_prompt: str
    corrupted_prompt: str
    target_token: str
    target_token_id: int
    foil_token: str
    foil_token_id: int
    site: HookSite = HookSite.RESID_POST
    mode: Literal["denoising", "noising"] = "denoising"
    clean_logit_diff: float
    corrupted_logit_diff: float
    tokens_clean: list[str] = Field(default_factory=list)
    tokens_corrupted: list[str] = Field(default_factory=list)
    grid: list[PatchCell] = Field(default_factory=list)
    sae_layer: int | None = None
    top_sae_features: list[FeaturePatchResult] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "patching"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.patch_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path

   
class FeatureExample(BaseModel):
    """One max-activating context snippet for a sparse SAE latent."""

    prompt: str
    position: int
    token_str: str
    activation: float
    context_snippet: str


class FeatureRecord(BaseModel):
    """Indexed semantic record for one SAE latent."""

    feature_id: int = Field(..., ge=0)
    sae_id: str
    layer: int = Field(..., ge=0)
    site: HookSite = HookSite.RESID_POST
    label: str
    description: str
    confidence: Literal["high", "medium", "low", "unlabeled"] = "medium"
    max_activation: float = 0.0
    mean_activation: float = 0.0
    activation_frequency: float = 0.0
    top_tokens: list[str] = Field(default_factory=list)
    top_promoted_tokens: list[str] = Field(default_factory=list)
    top_examples: list[FeatureExample] = Field(default_factory=list)
    source: Literal["sae_label", "autointerp", "corpus_scan", "manual"] = "autointerp"
    daftar_run_id: str | None = None

    def to_search_text(self) -> str:
        toks = ", ".join(self.top_tokens[:8])
        promo = ", ".join(self.top_promoted_tokens[:8])
        ex = " | ".join(e.context_snippet for e in self.top_examples[:3])
        return (
            f"Feature #{self.feature_id} L{self.layer}.{self.site.value} "
            f"Label: {self.label}. {self.description} "
            f"Active tokens: {toks}. Promoted tokens: {promo}. Examples: {ex}"
        ).strip()


class FeatureSearchHit(BaseModel):
    """One ranked result returned by semantic feature search."""

    feature_id: int
    sae_id: str
    layer: int
    site: HookSite
    label: str
    description: str
    confidence: str
    source: str
    max_activation: float
    top_tokens: list[str] = Field(default_factory=list)
    score: float


class AutoInterpReport(BaseModel):
    """Saved batch of locally generated feature interpretations."""

    autointerp_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    subject_model: str
    sae_spec: SAECheckpointSpec
    explainer_model: str
    n_prompts_scanned: int
    n_features_explained: int
    records: list[FeatureRecord] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "autointerp"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.autointerp_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class RouterDispatchResult(BaseModel):
    """Audited result of a FunctionGemma natural-language lab command."""

    dispatch_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    request: str
    router_model: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    daftar_run_id: str | None = None
    

class FeaturePolysemanticity(BaseModel):
    """Cross-domain polysemanticity and co-activation summary for one SAE latent."""

    feature_id: int
    label: str | None = None
    dominant_domain: str
    domain_entropy: float
    activation_frequency: float
    mean_coactivations: float
    domain_means: dict[str, float] = Field(default_factory=dict)


class GeometryReport(BaseModel):
    """Layer-wise representation geometry and SAE polysemanticity diagnostic report."""

    geometry_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    subject_model: str
    n_layers: int
    n_prompts: int
    total_tokens: int
    domains: list[str] = Field(default_factory=list)
    layer_participation_ratios: list[float] = Field(default_factory=list)
    layer_cka_matrix: list[list[float]] = Field(default_factory=list)
    steered_cka_by_layer: list[float] | None = None
    sae_id: str | None = None
    mean_domain_entropy: float | None = None
    monosemantic_features: list[FeaturePolysemanticity] = Field(default_factory=list)
    polysemantic_features: list[FeaturePolysemanticity] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "geometry"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.geometry_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path


class ScopeBenchTask(BaseModel):
    """Single minimal-pair causal evaluation task."""

    task_id: str
    category: Literal["ioi", "factual_recall", "negation", "refusal_sycophancy"]
    clean_prompt: str
    corrupted_prompt: str
    target_token: str
    foil_token: str
    candidate_features: list[int] | None = None


class TaskFaithfulnessResult(BaseModel):
    """Causal necessity, sufficiency, and selectivity scores for one ScopeBench task."""

    task_id: str
    category: str
    selected_feature_id: int
    selected_feature_label: str | None = None
    clean_logit_diff: float
    corrupted_logit_diff: float
    ablated_logit_diff: float
    steered_logit_diff: float
    necessity: float
    sufficiency: float
    control_kl: float
    selectivity: float


class ScopeBenchScorecard(BaseModel):
    """4-axis causal faithfulness and representation fidelity benchmark scorecard."""

    eval_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    subject_model: str
    sae_spec: SAECheckpointSpec
    layer: int
    site: HookSite = HookSite.RESID_POST
    n_tasks: int
    n_control_prompts: int
    mean_necessity: float
    mean_sufficiency: float
    mean_selectivity: float
    mean_control_kl: float
    mean_l0: float
    explained_variance_r2: float
    mean_cosine_similarity: float
    ce_loss_recovered: float
    composite_faithfulness: float
    mean_participation_ratio: float | None = None
    mean_domain_entropy: float | None = None
    category_scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    task_results: list[TaskFaithfulnessResult] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# tabir ScopeBench Scorecard ({self.eval_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Subject Model:** `{self.subject_model}`",
            f"- **SAE Checkpoint:** `{self.sae_spec.sae_id}` (`L{self.layer}.{self.site.value}`, "
            f"`d_model={self.sae_spec.d_model}`, `d_sae={self.sae_spec.d_sae}`)",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "## 4-Axis Causal Faithfulness Summary",
            "",
            "| Axis / Metric | Value |",
            "| :--- | ---: |",
            f"| **1. Causal Necessity** (mean ablation drop) | {self.mean_necessity * 100:.1f}% |",
            f"| **2. Causal Sufficiency** (mean feature patch recovery) | {self.mean_sufficiency * 100:.1f}% |",
            f"| **3. Selectivity** ($\\exp(-\\overline{{D}}_{{\\text{{KL}}}})$ on controls) | {self.mean_selectivity * 100:.1f}% |",
            f"| Mean Control $D_{{\\text{{KL}}}}$ (nats) | {self.mean_control_kl:.4f} |",
            f"| **4. Reconstruction CE Loss Recovered** | {self.ce_loss_recovered * 100:.2f}% |",
            f"| Explained Variance ($R^2$) | {self.explained_variance_r2:.4f} |",
            f"| Mean $L_0$ Sparsity | {self.mean_l0:.2f} |",
            f"| Mean Cosine Similarity | {self.mean_cosine_similarity:.4f} |",
            f"| **Composite Causal Faithfulness** | {self.composite_faithfulness * 100:.1f}% |",
            "",
            "## Per-Task Breakdown",
            "",
            "| Task | Category | Feature | Necessity | Sufficiency | Control KL | Selectivity |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for t in self.task_results:
            feat = f"#{t.selected_feature_id}" + (
                f" ({t.selected_feature_label})" if t.selected_feature_label else ""
            )
            lines.append(
                f"| `{t.task_id}` | {t.category} | {feat} | "
                f"{t.necessity * 100:+.1f}% | {t.sufficiency * 100:+.1f}% | "
                f"{t.control_kl:.4f} | {t.selectivity * 100:.1f}% |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "evals"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.eval_id}.json"
        md_path = out_dir / f"{self.eval_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path