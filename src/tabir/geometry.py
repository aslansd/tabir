from __future__ import annotations

import hashlib
import math
from pathlib import Path

import daftar
import numpy as np

from tabir.interventions import build_sae_hook
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeaturePolysemanticity,
    GeometryReport,
    HookSite,
    InterventionSpec,
)
from tabir.subject import SubjectBackend

DEFAULT_DOMAIN_PROMPTS: dict[str, tuple[str, ...]] = {
    "geography": (
        "The Eiffel Tower is located in the capital of France, Paris.",
        "Tokyo is the capital city of Japan near Mount Fuji.",
        "Tehran sits beneath the Alborz mountains in Iran.",
    ),
    "sentiment": (
        "The movie was not good and the ending was terrible.",
        "The concert was great and we had a wonderful evening.",
        "I would never recommend this awful film without warning.",
    ),
    "neuroscience": (
        "Each cortical neuron integrates synaptic inputs inside the brain.",
        "Biophysical modeling of cortex and synapse dynamics explains EEG waves.",
        "Sparse coding in sensory cortex reduces metabolic energy.",
    ),
    "mathematics": (
        "The eigenvalues of a symmetric matrix span an orthonormal vector basis.",
        "Compute the integral and vector sum to prove the theorem.",
        "Linear algebra relates singular values to matrix rank.",
    ),
}


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Exact centered Linear CKA between representation matrices X [N, d1] and Y [N, d2].

    Invariant to orthogonal rotations and isotropic scaling. Returns value in [0, 1].
    """
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    if x_f.ndim != 2 or y_f.ndim != 2:
        raise ValueError(f"linear_cka expects 2D matrices, got {x_f.shape} and {y_f.shape}")
    if x_f.shape[0] != y_f.shape[0]:
        raise ValueError(
            f"Sample count mismatch for linear_cka: {x_f.shape[0]} != {y_f.shape[0]}"
        )
    if x_f.shape[0] < 2:
        return 0.0

    xc = x_f - np.mean(x_f, axis=0, keepdims=True)
    yc = y_f - np.mean(y_f, axis=0, keepdims=True)

    # Use Gram matrices when N <= max(d1, d2) for speed on wide hidden dimensions
    n_samples = xc.shape[0]
    if n_samples <= max(xc.shape[1], yc.shape[1]):
        kx = xc @ xc.T
        ky = yc @ yc.T
        hsic_xy = float(np.sum(kx * ky))
        norm_x = float(np.linalg.norm(kx, ord="fro"))
        norm_y = float(np.linalg.norm(ky, ord="fro"))
    else:
        hsic_xy = float(np.sum((yc.T @ xc) ** 2))
        norm_x = float(np.linalg.norm(xc.T @ xc, ord="fro"))
        norm_y = float(np.linalg.norm(yc.T @ yc, ord="fro"))

    denom = norm_x * norm_y
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def participation_ratio(x: np.ndarray) -> float:
    """Effective dimensionality PR = (sum lambda_i)^2 / sum(lambda_i^2) of covariance."""
    x_f = np.asarray(x, dtype=np.float64)
    if x_f.ndim != 2 or x_f.shape[0] < 2:
        return 0.0
    xc = x_f - np.mean(x_f, axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    eigvals = s * s
    total = float(np.sum(eigvals))
    sq_total = float(np.sum(eigvals * eigvals))
    if total <= 1e-12 or sq_total <= 1e-24:
        return 0.0
    return float((total * total) / sq_total)


def compute_polysemanticity(
    acts_by_domain: dict[str, np.ndarray],
    feature_labels: dict[int, str] | None = None,
    min_active_tokens: int = 2,
    top_n: int = 8,
) -> tuple[float, list[FeaturePolysemanticity], list[FeaturePolysemanticity]]:
    """Measure normalized cross-domain entropy (0=monosemantic, 1=polysemantic) and co-activations."""
    domains = sorted(d for d, arr in acts_by_domain.items() if arr.shape[0] > 0)
    if not domains:
        return 0.0, [], []

    all_acts = np.concatenate([acts_by_domain[d] for d in domains], axis=0)
    n_tokens, d_sae = all_acts.shape
    if n_tokens == 0:
        return 0.0, [], []

    active_mask = all_acts > 0.0
    active_counts = np.sum(active_mask, axis=0)
    l0_per_tok = np.sum(active_mask, axis=1)

    domain_means_mat = np.stack(
        [np.mean(acts_by_domain[d], axis=0) for d in domains], axis=0
    )  # [D, d_sae]
    n_domains = len(domains)
    log_d = math.log(n_domains) if n_domains > 1 else 1.0
    labels = feature_labels or {}

    records: list[FeaturePolysemanticity] = []
    for fid in range(d_sae):
        cnt = int(active_counts[fid])
        if cnt < min_active_tokens:
            continue

        means = domain_means_mat[:, fid]
        m_sum = float(np.sum(means))
        if m_sum <= 1e-12:
            continue

        probs = means / m_sum
        nz_p = probs[probs > 1e-12]
        entropy = float(-np.sum(nz_p * np.log(nz_p)) / log_d) if n_domains > 1 else 0.0
        entropy = float(np.clip(entropy, 0.0, 1.0))

        dom_idx = int(np.argmax(means))
        firing_rows = active_mask[:, fid]
        mean_coact = float(np.mean(np.maximum(l0_per_tok[firing_rows] - 1, 0)))

        records.append(
            FeaturePolysemanticity(
                feature_id=fid,
                label=labels.get(fid),
                dominant_domain=domains[dom_idx],
                domain_entropy=round(entropy, 4),
                activation_frequency=round(cnt / n_tokens, 4),
                mean_coactivations=round(mean_coact, 2),
                domain_means={
                    d: round(float(means[i]), 4) for i, d in enumerate(domains)
                },
            )
        )

    if not records:
        return 0.0, [], []

    mean_entropy = round(float(np.mean([r.domain_entropy for r in records])), 4)
    mono = sorted(
        records, key=lambda r: (r.domain_entropy, -r.activation_frequency)
    )[:top_n]
    poly = sorted(
        records, key=lambda r: (-r.domain_entropy, -r.activation_frequency)
    )[:top_n]
    return mean_entropy, mono, poly


class GeometryEngine:
    """Runs layer-wise Linear CKA, Participation Ratio, and SAE polysemanticity diagnostics."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def analyze(
        self,
        prompts_by_domain: dict[str, list[str]] | None = None,
        sae: JumpReLUSAE | None = None,
        intervention: InterventionSpec | None = None,
        top_n_features: int = 8,
        save: bool = True,
    ) -> GeometryReport:
        if intervention is not None and sae is None:
            raise ValueError("An SAE is required when measuring steered CKA drift.")

        domain_map: dict[str, list[str]] = (
            prompts_by_domain
            if prompts_by_domain is not None
            else {k: list(v) for k, v in DEFAULT_DOMAIN_PROMPTS.items()}
        )
        domains = sorted(domain_map.keys())
        all_prompts = [p for d in domains for p in domain_map[d]]
        if not all_prompts:
            raise ValueError("At least one prompt is required for geometry analysis.")

        all_layers = list(range(self.subject.n_layers))
        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id if sae else 'none'}|"
            f"{intervention}|{'||'.join(all_prompts)}".encode()
        ).hexdigest()[:10]
        geo_id = f"geo-{digest}"

        params = {
            "geometry_id": geo_id,
            "subject_model": self.subject.model_id,
            "n_layers": self.subject.n_layers,
            "n_prompts": len(all_prompts),
            "domains": domains,
            "sae_id": sae.spec.sae_id if sae is not None else "",
            "has_intervention": intervention is not None,
        }

        with daftar.track("tabir.geometry.analyze", params=params, seed=0) as run:
            layer_buckets: dict[int, list[np.ndarray]] = {l_idx: [] for l_idx in all_layers}
            steered_buckets: dict[int, list[np.ndarray]] = {l_idx: [] for l_idx in all_layers}
            sae_domain_acts: dict[str, list[np.ndarray]] = {d: [] for d in domains}

            hook = (
                build_sae_hook(sae=sae, spec=intervention)
                if (sae is not None and intervention is not None)
                else None
            )

            for dom in domains:
                for prompt in domain_map[dom]:
                    fwd = self.subject.forward_with_cache(
                        prompt=prompt,
                        layers=all_layers,
                        site=HookSite.RESID_POST,
                    )
                    start = 1 if len(fwd.token_ids) > 1 else 0
                    for l_idx in all_layers:
                        layer_buckets[l_idx].append(fwd.activations[l_idx][start:])

                    if sae is not None:
                        sae_act_in = fwd.activations[sae.spec.layer][start:]
                        sae_domain_acts[dom].append(sae.encode(sae_act_in))

                    if hook is not None:
                        s_fwd = self.subject.forward_with_cache(
                            prompt=prompt,
                            layers=all_layers,
                            site=HookSite.RESID_POST,
                            hook_fn=hook,
                        )
                        for l_idx in all_layers:
                            steered_buckets[l_idx].append(s_fwd.activations[l_idx][start:])

            layer_mats = [np.concatenate(layer_buckets[l_idx], axis=0) for l_idx in all_layers]
            total_tokens = int(layer_mats[0].shape[0])

            prs = [round(participation_ratio(mat), 4) for mat in layer_mats]
            cka_mat: list[list[float]] = [
                [0.0 for _ in all_layers] for _ in all_layers
            ]
            for i in all_layers:
                cka_mat[i][i] = 1.0
                for j in range(i + 1, self.subject.n_layers):
                    val = round(linear_cka(layer_mats[i], layer_mats[j]), 4)
                    cka_mat[i][j] = val
                    cka_mat[j][i] = val

            steered_cka: list[float] | None = None
            if hook is not None:
                steered_mats = [
                    np.concatenate(steered_buckets[l_idx], axis=0) for l_idx in all_layers
                ]
                steered_cka = [
                    round(linear_cka(layer_mats[l_idx], steered_mats[l_idx]), 4)
                    for l_idx in all_layers
                ]

            mean_entropy: float | None = None
            mono_feats: list[FeaturePolysemanticity] = []
            poly_feats: list[FeaturePolysemanticity] = []
            if sae is not None:
                concat_dom = {
                    d: (
                        np.concatenate(sae_domain_acts[d], axis=0)
                        if sae_domain_acts[d]
                        else np.zeros((0, sae.d_sae), dtype=np.float32)
                    )
                    for d in domains
                }
                mean_entropy, mono_feats, poly_feats = compute_polysemanticity(
                    acts_by_domain=concat_dom,
                    feature_labels=sae.feature_labels,
                    top_n=top_n_features,
                )

            run.log_result("total_tokens", total_tokens)
            run.log_result("mean_participation_ratio", round(float(np.mean(prs)), 4))
            run.log_result("first_to_last_cka", cka_mat[0][-1])
            if mean_entropy is not None:
                run.log_result("mean_domain_entropy", mean_entropy)
            if steered_cka is not None:
                run.log_result("final_layer_steered_cka", steered_cka[-1])
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = GeometryReport(
            geometry_id=geo_id,
            subject_model=self.subject.model_id,
            n_layers=self.subject.n_layers,
            n_prompts=len(all_prompts),
            total_tokens=total_tokens,
            domains=domains,
            layer_participation_ratios=prs,
            layer_cka_matrix=cka_mat,
            steered_cka_by_layer=steered_cka,
            sae_id=sae.spec.sae_id if sae is not None else None,
            mean_domain_entropy=mean_entropy,
            monosemantic_features=mono_feats,
            polysemantic_features=poly_feats,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report