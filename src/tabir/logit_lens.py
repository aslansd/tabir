from __future__ import annotations

import hashlib
from pathlib import Path

import daftar
import numpy as np

from tabir.interventions import build_sae_hook
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    HookSite,
    InterventionSpec,
    LogitLensLayerEntry,
    LogitLensReport,
    TokenLogit,
)
from tabir.subject import ForwardOutput, SubjectBackend, softmax_1d


def _shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


class LogitLensEngine:
    """Computes layer-by-layer Logit Lens trajectories with optional causal intervention."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def _summarize_layers(
        self,
        fwd: ForwardOutput,
        pos: int,
        target_id: int | None,
        top_k: int,
    ) -> list[LogitLensLayerEntry]:
        entries: list[LogitLensLayerEntry] = []
        for layer_idx in range(self.subject.n_layers):
            res_vec = fwd.activations[layer_idx][pos]  # [d_model]
            logits = self.subject.project_to_logits(res_vec)
            probs = softmax_1d(logits)

            top_idx = np.argsort(logits)[::-1][:top_k]
            top_toks = [
                TokenLogit(
                    token_id=int(tid),
                    token_str=self.subject.decode_token(int(tid)),
                    logit=round(float(logits[tid]), 4),
                    prob=round(float(probs[tid]), 5),
                )
                for tid in top_idx
            ]

            t_logit: float | None = None
            t_prob: float | None = None
            t_rank: int | None = None
            if target_id is not None:
                t_logit = round(float(logits[target_id]), 4)
                t_prob = round(float(probs[target_id]), 5)
                # 1-based rank: number of tokens strictly higher + 1
                t_rank = int(np.sum(logits > logits[target_id])) + 1

            entries.append(
                LogitLensLayerEntry(
                    layer=layer_idx,
                    top_tokens=top_toks,
                    target_token_logit=t_logit,
                    target_token_prob=t_prob,
                    target_token_rank=t_rank,
                    entropy=round(_shannon_entropy(probs), 4),
                )
            )
        return entries

    def inspect(
        self,
        prompt: str,
        position: int = -1,
        target_token: str | None = None,
        top_k: int = 5,
        sae: JumpReLUSAE | None = None,
        intervention: InterventionSpec | None = None,
        save: bool = True,
    ) -> LogitLensReport:
        if intervention is not None and sae is None:
            raise ValueError("An SAE must be provided when inspecting an intervened Logit Lens.")

        target_id: int | None = None
        resolved_target: str | None = None
        if target_token is not None:
            target_id = self.subject.encode_single_token(target_token)
            resolved_target = self.subject.decode_token(target_id)

        all_layers = list(range(self.subject.n_layers))
        digest = hashlib.sha256(
            f"{self.subject.model_id}|{position}|{target_token}|{intervention}|{prompt}".encode()
        ).hexdigest()[:10]
        lens_id = f"lens-{digest}"

        params = {
            "lens_id": lens_id,
            "subject_model": self.subject.model_id,
            "position": position,
            "target_token": resolved_target or "",
            "has_intervention": intervention is not None,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }

        with daftar.track("tabir.logit_lens.run", params=params, seed=0) as run:
            base_fwd = self.subject.forward_with_cache(
                prompt=prompt,
                layers=all_layers,
                site=HookSite.RESID_POST,
            )
            seq_len = len(base_fwd.token_ids)
            pos = position if position >= 0 else seq_len + position
            if not (0 <= pos < seq_len):
                raise ValueError(f"Position {position} out of bounds for sequence length {seq_len}.")

            base_entries = self._summarize_layers(base_fwd, pos, target_id, top_k)

            if intervention is not None and sae is not None:
                hook = build_sae_hook(sae=sae, spec=intervention)
                int_fwd = self.subject.forward_with_cache(
                    prompt=prompt,
                    layers=all_layers,
                    site=HookSite.RESID_POST,
                    hook_fn=hook,
                )
                active_entries = self._summarize_layers(int_fwd, pos, target_id, top_k)
                baseline_entries: list[LogitLensLayerEntry] | None = base_entries
            else:
                active_entries = base_entries
                baseline_entries = None

            final_entry = active_entries[-1]
            run.log_result("final_top_token", final_entry.top_tokens[0].token_str)
            run.log_result("final_entropy", final_entry.entropy)
            if final_entry.target_token_prob is not None:
                run.log_result("final_target_prob", final_entry.target_token_prob)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = LogitLensReport(
            lens_id=lens_id,
            prompt=prompt,
            subject_model=self.subject.model_id,
            position=pos,
            token_str=base_fwd.token_strs[pos],
            target_token=resolved_target,
            target_token_id=target_id,
            intervention_spec=intervention,
            layers=active_entries,
            baseline_layers=baseline_entries,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report