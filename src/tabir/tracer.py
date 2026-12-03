from __future__ import annotations

import hashlib
from pathlib import Path

import daftar
import numpy as np

from tabir.sae import JumpReLUSAE, compute_reconstruction_metrics
from tabir.schema import (
    FeatureActivation,
    HookSite,
    ReconstructionAuditReport,
    TokenFeatureSlice,
    TokenLogit,
    TraceBundle,
)
from tabir.subject import SubjectBackend, softmax_1d


class TraceEngine:
    """Runs hooked SAE traces and multi-prompt reconstruction audits logged in daftar."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def trace_prompt(
        self,
        prompt: str,
        sae: JumpReLUSAE,
        layer: int | None = None,
        site: HookSite | None = None,
        top_k: int = 8,
        top_logits: int = 8,
        save: bool = True,
    ) -> TraceBundle:
        target_layer = sae.spec.layer if layer is None else layer
        target_site = sae.spec.site if site is None else site

        if sae.d_model != self.subject.d_model:
            raise ValueError(
                f"Dimension mismatch: subject d_model={self.subject.d_model} != "
                f"SAE d_model={sae.d_model}"
            )

        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id}|{target_layer}|{prompt}".encode()
        ).hexdigest()[:10]
        trace_id = f"trace-{digest}"

        params = {
            "trace_id": trace_id,
            "subject_model": self.subject.model_id,
            "sae_id": sae.spec.sae_id,
            "sae_sha256": sae.spec.sha256,
            "layer": target_layer,
            "site": target_site.value,
            "top_k": top_k,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }

        with daftar.track("tabir.trace.prompt", params=params, seed=0) as run:
            if sae.spec.local_path:
                run.add_input(sae.spec.local_path)

            fwd = self.subject.forward_with_cache(
                prompt=prompt,
                layers=[target_layer],
                site=target_site,
            )
            x = fwd.activations[target_layer]  # [seq_len, d_model]
            acts, x_hat = sae.reconstruct(x)
            overall_metrics = compute_reconstruction_metrics(x, x_hat, acts)

            token_slices: list[TokenFeatureSlice] = []
            for pos, (tid, tstr) in enumerate(
                zip(fwd.token_ids, fwd.token_strs, strict=True)
            ):
                row_acts = acts[pos]
                nz_indices = np.flatnonzero(row_acts > 0.0)
                if nz_indices.size > 0:
                    order = nz_indices[np.argsort(row_acts[nz_indices])[::-1]][:top_k]
                else:
                    order = np.array([], dtype=np.int64)

                top_feats = [
                    FeatureActivation(
                        feature_id=int(fid),
                        activation=round(float(row_acts[fid]), 4),
                        decoder_norm=round(sae.decoder_norm(int(fid)), 4),
                        label=sae.feature_labels.get(int(fid)),
                    )
                    for fid in order
                ]
                
                tok_x = x[pos]
                tok_xh = x_hat[pos]
                tok_res = float(np.sum((tok_x - tok_xh) ** 2))
                tok_tot = float(np.sum((tok_x - float(np.mean(tok_x))) ** 2))
                tok_r2 = round(1.0 - (tok_res / max(tok_tot, 1e-12)), 5)

                token_slices.append(
                    TokenFeatureSlice(
                        position=pos,
                        token_id=tid,
                        token_str=tstr,
                        l0=int(nz_indices.size),
                        activation_norm=round(float(np.linalg.norm(x[pos])), 4),
                        reconstruction_r2=tok_r2,
                        top_features=top_feats,
                    )
                )

            last_logits = fwd.logits[-1]
            probs = softmax_1d(last_logits)
            top_idx = np.argsort(last_logits)[::-1][:top_logits]
            top_next = [
                TokenLogit(
                    token_id=int(tid),
                    token_str=self.subject.decode_token(int(tid)),
                    logit=round(float(last_logits[tid]), 4),
                    prob=round(float(probs[tid]), 5),
                )
                for tid in top_idx
            ]

            run.log_result("n_tokens", len(token_slices))
            run.log_result("mean_l0", overall_metrics["mean_l0"])
            run.log_result("explained_variance_r2", overall_metrics["explained_variance_r2"])
            run.log_result("ce_loss_clean", round(fwd.ce_loss, 5))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        bundle = TraceBundle(
            trace_id=trace_id,
            prompt=prompt,
            subject_model=self.subject.model_id,
            device=self.subject.device,
            n_layers=self.subject.n_layers,
            d_model=self.subject.d_model,
            layer=target_layer,
            site=target_site,
            sae_spec=sae.spec,
            tokens=token_slices,
            top_next_tokens=top_next,
            reconstruction_metrics=overall_metrics | {"ce_loss_clean": round(fwd.ce_loss, 5)},
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            bundle.save(self.workspace_dir)
        return bundle

    def audit_reconstruction(
        self,
        prompts: list[str],
        sae: JumpReLUSAE,
        layer: int | None = None,
        site: HookSite | None = None,
        save: bool = True,
    ) -> ReconstructionAuditReport:
        """Evaluate SAE sparsity, R^2, cosine similarity, and CE loss recovered."""
        if not prompts:
            raise ValueError("At least one prompt is required for reconstruction audit.")

        target_layer = sae.spec.layer if layer is None else layer
        target_site = sae.spec.site if site is None else site

        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id}|{target_layer}|{'||'.join(prompts)}".encode()
        ).hexdigest()[:10]
        audit_id = f"audit-{digest}"

        params = {
            "audit_id": audit_id,
            "subject_model": self.subject.model_id,
            "sae_id": sae.spec.sae_id,
            "layer": target_layer,
            "site": target_site.value,
            "n_prompts": len(prompts),
        }

        with daftar.track("tabir.audit.reconstruction", params=params, seed=0) as run:
            all_x: list[np.ndarray] = []
            all_xh: list[np.ndarray] = []
            all_acts: list[np.ndarray] = []
            ce_clean_list: list[float] = []
            ce_recon_list: list[float] = []
            ce_zero_list: list[float] = []

            def _recon_hook(_l: int, act: np.ndarray) -> np.ndarray:
                _, xh = sae.reconstruct(act)
                return xh

            def _zero_hook(_l: int, act: np.ndarray) -> np.ndarray:
                return np.zeros_like(act)

            for prompt in prompts:
                out_clean = self.subject.forward_with_cache(
                    prompt=prompt, layers=[target_layer], site=target_site
                )
                x = out_clean.activations[target_layer]
                acts, xh = sae.reconstruct(x)
                all_x.append(x)
                all_xh.append(xh)
                all_acts.append(acts)
                ce_clean_list.append(out_clean.ce_loss)

                out_recon = self.subject.forward_with_cache(
                    prompt=prompt,
                    layers=[target_layer],
                    site=target_site,
                    hook_fn=_recon_hook,
                )
                ce_recon_list.append(out_recon.ce_loss)

                out_zero = self.subject.forward_with_cache(
                    prompt=prompt,
                    layers=[target_layer],
                    site=target_site,
                    hook_fn=_zero_hook,
                )
                ce_zero_list.append(out_zero.ce_loss)

            cat_x = np.concatenate(all_x, axis=0)
            cat_xh = np.concatenate(all_xh, axis=0)
            cat_acts = np.concatenate(all_acts, axis=0)
            metrics = compute_reconstruction_metrics(cat_x, cat_xh, cat_acts)

            ce_clean = float(np.mean(ce_clean_list))
            ce_recon = float(np.mean(ce_recon_list))
            ce_zero = float(np.mean(ce_zero_list))
            denom = ce_zero - ce_clean
            ce_recovered = 1.0 if abs(denom) < 1e-9 else (ce_zero - ce_recon) / denom

            run.log_result("total_tokens", int(cat_x.shape[0]))
            run.log_result("mean_l0", metrics["mean_l0"])
            run.log_result("explained_variance_r2", metrics["explained_variance_r2"])
            run.log_result("ce_loss_recovered", round(ce_recovered, 5))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = ReconstructionAuditReport(
            audit_id=audit_id,
            subject_model=self.subject.model_id,
            layer=target_layer,
            site=target_site,
            sae_spec=sae.spec,
            n_prompts=len(prompts),
            total_tokens=int(cat_x.shape[0]),
            mean_l0=metrics["mean_l0"],
            explained_variance_r2=metrics["explained_variance_r2"],
            mean_cosine_similarity=metrics["mean_cosine_similarity"],
            ce_loss_clean=round(ce_clean, 5),
            ce_loss_reconstructed=round(ce_recon, 5),
            ce_loss_zero_ablation=round(ce_zero, 5),
            ce_loss_recovered=round(ce_recovered, 5),
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report