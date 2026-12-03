from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import daftar
import numpy as np

from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeaturePatchResult,
    HookSite,
    PatchCell,
    PatchingGridReport,
)
from tabir.subject import SubjectBackend


class ActivationPatchingEngine:
    """Denoising and noising activation patching across layers, tokens, and SAE latents."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def patch_grid(
        self,
        clean_prompt: str,
        corrupted_prompt: str,
        target_token: str,
        foil_token: str,
        layers: list[int] | None = None,
        site: HookSite = HookSite.RESID_POST,
        mode: Literal["denoising", "noising"] = "denoising",
        sae: JumpReLUSAE | None = None,
        top_k_features: int = 10,
        save: bool = True,
    ) -> PatchingGridReport:
        target_id = self.subject.encode_single_token(target_token)
        foil_id = self.subject.encode_single_token(foil_token)
        target_str = self.subject.decode_token(target_id)
        foil_str = self.subject.decode_token(foil_id)

        sweep_layers = (
            list(range(self.subject.n_layers))
            if layers is None
            else sorted(set(layers))
        )

        digest = hashlib.sha256(
            f"{self.subject.model_id}|{mode}|{site.value}|{target_id}|{foil_id}|"
            f"{clean_prompt}|{corrupted_prompt}".encode()
        ).hexdigest()[:10]
        patch_id = f"patch-{digest}"

        params = {
            "patch_id": patch_id,
            "subject_model": self.subject.model_id,
            "mode": mode,
            "site": site.value,
            "target_token": target_str,
            "foil_token": foil_str,
            "n_layers_swept": len(sweep_layers),
            "with_sae": sae is not None,
        }

        with daftar.track("tabir.patching.grid", params=params, seed=0) as run:
            cache_layers = sorted(
                set(sweep_layers + ([sae.spec.layer] if sae is not None else []))
            )
            clean_fwd = self.subject.forward_with_cache(
                prompt=clean_prompt,
                layers=cache_layers,
                site=site,
            )
            corrupt_fwd = self.subject.forward_with_cache(
                prompt=corrupted_prompt,
                layers=cache_layers,
                site=site,
            )

            clean_diff = float(
                clean_fwd.logits[-1, target_id] - clean_fwd.logits[-1, foil_id]
            )
            corrupt_diff = float(
                corrupt_fwd.logits[-1, target_id] - corrupt_fwd.logits[-1, foil_id]
            )
            denom = clean_diff - corrupt_diff
            safe_denom = denom if abs(denom) > 1e-6 else (1e-6 if denom >= 0 else -1e-6)

            len_c = len(clean_fwd.token_ids)
            len_x = len(corrupt_fwd.token_ids)
            n_aligned = min(len_c, len_x)

            # Align positions from the right when prompt token counts differ
            offset_c = len_c - n_aligned
            offset_x = len_x - n_aligned

            base_prompt = corrupted_prompt if mode == "denoising" else clean_prompt
            donor_cache = clean_fwd.activations if mode == "denoising" else corrupt_fwd.activations

            cells: list[PatchCell] = []
            for layer_idx in sweep_layers:
                donor_act = donor_cache[layer_idx]
                for rel_pos in range(n_aligned):
                    donor_pos = (offset_c if mode == "denoising" else offset_x) + rel_pos
                    host_pos = (offset_x if mode == "denoising" else offset_c) + rel_pos

                    def _make_pos_patch(
                        l_idx: int = layer_idx,
                        h_pos: int = host_pos,
                        vec: np.ndarray = donor_act[donor_pos],
                    ):
                        def _hook(cur_l: int, act: np.ndarray) -> np.ndarray:
                            if cur_l == l_idx:
                                out = act.copy()
                                out[h_pos] = vec
                                return out
                            return act

                        return _hook

                    patched = self.subject.forward_with_cache(
                        prompt=base_prompt,
                        layers=[layer_idx],
                        site=site,
                        hook_fn=_make_pos_patch(),
                    )
                    p_diff = float(
                        patched.logits[-1, target_id] - patched.logits[-1, foil_id]
                    )
                    if mode == "denoising":
                        rec = (p_diff - corrupt_diff) / safe_denom
                    else:
                        rec = (clean_diff - p_diff) / safe_denom

                    tok_label = (
                        clean_fwd.token_strs[donor_pos]
                        if mode == "denoising"
                        else corrupt_fwd.token_strs[host_pos]
                    )
                    cells.append(
                        PatchCell(
                            layer=layer_idx,
                            position=host_pos,
                            token_str=tok_label,
                            logit_diff=round(p_diff, 4),
                            recovery=round(float(rec), 4),
                        )
                    )

            # Optional single-latent SAE feature patching at sae.spec.layer
            sae_results: list[FeaturePatchResult] = []
            sae_layer: int | None = None
            if sae is not None:
                sae_layer = sae.spec.layer
                clean_acts = sae.encode(clean_fwd.activations[sae_layer])
                corrupt_acts = sae.encode(corrupt_fwd.activations[sae_layer])

                # Compare aligned non-BOS slices
                start_rel = 1 if n_aligned > 1 else 0
                c_slice = clean_acts[offset_c + start_rel : offset_c + n_aligned]
                x_slice = corrupt_acts[offset_x + start_rel : offset_x + n_aligned]
                max_abs_diff = np.max(np.abs(c_slice - x_slice), axis=0)

                cand_ids = np.argsort(max_abs_diff)[::-1][:top_k_features]
                for fid_raw in cand_ids:
                    fid = int(fid_raw)
                    if max_abs_diff[fid] <= 1e-6:
                        continue

                    donor_vals = (
                        c_slice[:, fid] if mode == "denoising" else x_slice[:, fid]
                    )
                    host_start = (offset_x if mode == "denoising" else offset_c) + start_rel
                    host_end = host_start + (n_aligned - start_rel)

                    def _make_feat_patch(
                        f_idx: int = fid,
                        vals: np.ndarray = donor_vals,
                        h_s: int = host_start,
                        h_e: int = host_end,
                        l_idx: int = sae_layer,
                    ):
                        def _hook(cur_l: int, act: np.ndarray) -> np.ndarray:
                            if cur_l != l_idx:
                                return act
                            orig = sae.encode(act)
                            mod = orig.copy()
                            mod[h_s:h_e, f_idx] = vals
                            return sae.splice(act, mod)

                        return _hook

                    patched_f = self.subject.forward_with_cache(
                        prompt=base_prompt,
                        layers=[sae_layer],
                        site=sae.spec.site,
                        hook_fn=_make_feat_patch(),
                    )
                    pf_diff = float(
                        patched_f.logits[-1, target_id] - patched_f.logits[-1, foil_id]
                    )
                    if mode == "denoising":
                        f_rec = (pf_diff - corrupt_diff) / safe_denom
                    else:
                        f_rec = (clean_diff - pf_diff) / safe_denom

                    sae_results.append(
                        FeaturePatchResult(
                            feature_id=fid,
                            label=sae.feature_labels.get(fid),
                            max_abs_act_diff=round(float(max_abs_diff[fid]), 4),
                            logit_diff=round(pf_diff, 4),
                            recovery=round(float(f_rec), 4),
                        )
                    )

                sae_results.sort(key=lambda r: r.recovery, reverse=True)

            peak_cell = max(cells, key=lambda c: c.recovery) if cells else None
            run.log_result("clean_logit_diff", round(clean_diff, 4))
            run.log_result("corrupted_logit_diff", round(corrupt_diff, 4))
            if peak_cell is not None:
                run.log_result("peak_layer", peak_cell.layer)
                run.log_result("peak_position", peak_cell.position)
                run.log_result("peak_recovery", peak_cell.recovery)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = PatchingGridReport(
            patch_id=patch_id,
            subject_model=self.subject.model_id,
            clean_prompt=clean_prompt,
            corrupted_prompt=corrupted_prompt,
            target_token=target_str,
            target_token_id=target_id,
            foil_token=foil_str,
            foil_token_id=foil_id,
            site=site,
            mode=mode,
            clean_logit_diff=round(clean_diff, 4),
            corrupted_logit_diff=round(corrupt_diff, 4),
            tokens_clean=clean_fwd.token_strs,
            tokens_corrupted=corrupt_fwd.token_strs,
            grid=cells,
            sae_layer=sae_layer,
            top_sae_features=sae_results,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report