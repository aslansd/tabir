from __future__ import annotations

import hashlib
import json
from pathlib import Path

import daftar
import numpy as np

from tabir.sae import JumpReLUSAE
from tabir.schema import (
    InterventionKind,
    InterventionReport,
    InterventionSpec,
    TokenDelta,
    TokenLogit,
)
from tabir.subject import ActivationHookFn, SubjectBackend, softmax_1d


def kl_and_js_divergence(p_base: np.ndarray, p_int: np.ndarray) -> tuple[float, float]:
    """Compute D_KL(p_base || p_int) and symmetric JS divergence in nats."""
    eps = 1e-12
    p = np.clip(np.asarray(p_base, dtype=np.float64), eps, 1.0)
    q = np.clip(np.asarray(p_int, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p)
    q = q / np.sum(q)

    kl = float(np.sum(p * (np.log(p) - np.log(q))))
    m = 0.5 * (p + q)
    js = 0.5 * float(np.sum(p * (np.log(p) - np.log(m)))) + 0.5 * float(
        np.sum(q * (np.log(q) - np.log(m)))
    )
    return max(0.0, kl), max(0.0, js)


def build_sae_hook(
    sae: JumpReLUSAE,
    spec: InterventionSpec,
    mean_acts: np.ndarray | None = None,
) -> ActivationHookFn:
    """Create a residual/site forward hook applying sparse latent edits."""

    def _hook(layer_idx: int, act: np.ndarray) -> np.ndarray:
        if layer_idx != spec.layer:
            return act

        seq_len = act.shape[0]
        orig_acts = sae.encode(act)
        mod_acts = orig_acts.copy()

        for edit in spec.edits:
            if not (0 <= edit.feature_id < sae.d_sae):
                raise ValueError(
                    f"feature_id {edit.feature_id} out of range for d_sae={sae.d_sae}"
                )

            if edit.positions is not None:
                pos_indices = [
                    p if p >= 0 else seq_len + p
                    for p in edit.positions
                ]
                pos_indices = [p for p in pos_indices if 0 <= p < seq_len]
            else:
                start = 0 if (spec.apply_to_bos or seq_len <= 1) else 1
                pos_indices = list(range(start, seq_len))

            if not pos_indices:
                continue

            fid = edit.feature_id
            if edit.kind == InterventionKind.CLAMP:
                mod_acts[pos_indices, fid] = float(edit.value)
            elif edit.kind == InterventionKind.ADD:
                mod_acts[pos_indices, fid] = mod_acts[pos_indices, fid] + float(edit.value)
            elif edit.kind == InterventionKind.SCALE:
                mod_acts[pos_indices, fid] = mod_acts[pos_indices, fid] * float(edit.value)
            elif edit.kind == InterventionKind.ABLATE_ZERO:
                mod_acts[pos_indices, fid] = 0.0
            elif edit.kind == InterventionKind.ABLATE_MEAN:
                if mean_acts is not None:
                    fill_val = float(mean_acts[fid])
                else:
                    non_bos = orig_acts[1:, fid] if seq_len > 1 else orig_acts[:, fid]
                    fill_val = float(np.mean(non_bos))
                mod_acts[pos_indices, fid] = fill_val

        if spec.preserve_error:
            return sae.splice(act, mod_acts)
        return sae.decode(mod_acts)

    return _hook


class InterventionEngine:
    """Executes causal SAE clamping, additive steering, and ablation experiments."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def _top_tokens(self, logits_1d: np.ndarray, probs_1d: np.ndarray, k: int) -> list[TokenLogit]:
        idx = np.argsort(logits_1d)[::-1][:k]
        return [
            TokenLogit(
                token_id=int(tid),
                token_str=self.subject.decode_token(int(tid)),
                logit=round(float(logits_1d[tid]), 4),
                prob=round(float(probs_1d[tid]), 5),
            )
            for tid in idx
        ]

    def run_intervention(
        self,
        prompt: str,
        sae: JumpReLUSAE,
        spec: InterventionSpec,
        top_k: int = 8,
        max_new_tokens: int = 0,
        mean_acts: np.ndarray | None = None,
        save: bool = True,
    ) -> InterventionReport:
        if sae.d_model != self.subject.d_model:
            raise ValueError(
                f"Dimension mismatch: subject d_model={self.subject.d_model} != "
                f"SAE d_model={sae.d_model}"
            )

        spec_json = json.dumps(spec.model_dump(mode="json"), sort_keys=True)
        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id}|{spec_json}|{prompt}".encode()
        ).hexdigest()[:10]
        intervention_id = f"int-{digest}"

        params = {
            "intervention_id": intervention_id,
            "subject_model": self.subject.model_id,
            "sae_id": sae.spec.sae_id,
            "sae_sha256": sae.spec.sha256,
            "layer": spec.layer,
            "site": spec.site.value,
            "preserve_error": spec.preserve_error,
            "n_edits": len(spec.edits),
            "edits": [e.model_dump(mode="json") for e in spec.edits],
            "max_new_tokens": max_new_tokens,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }

        hook = build_sae_hook(sae=sae, spec=spec, mean_acts=mean_acts)

        with daftar.track("tabir.intervention.run", params=params, seed=0) as run:
            if sae.spec.local_path:
                run.add_input(sae.spec.local_path)

            base_out = self.subject.forward_with_cache(
                prompt=prompt,
                layers=[spec.layer],
                site=spec.site,
            )
            int_out = self.subject.forward_with_cache(
                prompt=prompt,
                layers=[spec.layer],
                site=spec.site,
                hook_fn=hook,
            )

            base_logits = base_out.logits[-1]
            int_logits = int_out.logits[-1]
            base_probs = softmax_1d(base_logits)
            int_probs = softmax_1d(int_logits)

            kl, js = kl_and_js_divergence(base_probs, int_probs)
            deltas = int_logits - base_logits

            promoted_idx = np.argsort(deltas)[::-1][:top_k]
            demoted_idx = np.argsort(deltas)[:top_k]

            def _make_delta(tid: int) -> TokenDelta:
                return TokenDelta(
                    token_id=tid,
                    token_str=self.subject.decode_token(tid),
                    baseline_logit=round(float(base_logits[tid]), 4),
                    intervened_logit=round(float(int_logits[tid]), 4),
                    delta_logit=round(float(deltas[tid]), 4),
                    baseline_prob=round(float(base_probs[tid]), 5),
                    intervened_prob=round(float(int_probs[tid]), 5),
                    delta_prob=round(float(int_probs[tid] - base_probs[tid]), 5),
                )

            promoted = [_make_delta(int(i)) for i in promoted_idx]
            demoted = [_make_delta(int(i)) for i in demoted_idx]

            base_comp = ""
            int_comp = ""
            if max_new_tokens > 0:
                base_comp = self.subject.generate_with_hook(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    layers=[],
                    site=spec.site,
                    hook_fn=None,
                )
                int_comp = self.subject.generate_with_hook(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    layers=[spec.layer],
                    site=spec.site,
                    hook_fn=hook,
                )

            run.log_result("kl_divergence", round(kl, 6))
            run.log_result("js_divergence", round(js, 6))
            run.log_result("ce_loss_baseline", round(base_out.ce_loss, 5))
            run.log_result("ce_loss_intervened", round(int_out.ce_loss, 5))
            run.log_result("top_promoted_token", promoted[0].token_str if promoted else "")
            run.log_result("top_promoted_delta_logit", promoted[0].delta_logit if promoted else 0.0)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = InterventionReport(
            intervention_id=intervention_id,
            prompt=prompt,
            subject_model=self.subject.model_id,
            device=self.subject.device,
            sae_spec=sae.spec,
            spec=spec,
            baseline_top_tokens=self._top_tokens(base_logits, base_probs, top_k),
            intervened_top_tokens=self._top_tokens(int_logits, int_probs, top_k),
            promoted_tokens=promoted,
            demoted_tokens=demoted,
            kl_divergence=round(kl, 6),
            js_divergence=round(js, 6),
            ce_loss_baseline=round(base_out.ce_loss, 5),
            ce_loss_intervened=round(int_out.ce_loss, 5),
            baseline_completion=base_comp,
            intervened_completion=int_comp,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report