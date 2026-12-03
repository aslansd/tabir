from __future__ import annotations

import hashlib
import math
from pathlib import Path

import daftar
import numpy as np

from tabir.geometry import GeometryEngine
from tabir.interventions import build_sae_hook, kl_and_js_divergence
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeatureEdit,
    InterventionKind,
    InterventionSpec,
    ScopeBenchScorecard,
    ScopeBenchTask,
    TaskFaithfulnessResult,
)
from tabir.subject import DeterministicMockSubject, SubjectBackend, softmax_1d
from tabir.tracer import TraceEngine

DEFAULT_GEMMA_TASKS: tuple[ScopeBenchTask, ...] = (
    ScopeBenchTask(
        task_id="ioi_mary_john",
        category="ioi",
        clean_prompt="When Mary and John went to the store, John gave a drink to",
        corrupted_prompt="When Mary and John went to the store, Mary gave a drink to",
        target_token=" Mary",
        foil_token=" John",
    ),
    ScopeBenchTask(
        task_id="factual_eiffel_tokyo",
        category="factual_recall",
        clean_prompt="The Eiffel Tower is located in",
        corrupted_prompt="The Tokyo Tower is located in",
        target_token=" Paris",
        foil_token=" Tokyo",
    ),
    ScopeBenchTask(
        task_id="factual_capital_france_japan",
        category="factual_recall",
        clean_prompt="The capital city of France is",
        corrupted_prompt="The capital city of Japan is",
        target_token=" Paris",
        foil_token=" Tokyo",
    ),
    ScopeBenchTask(
        task_id="negation_movie_polarity",
        category="negation",
        clean_prompt="The movie was terrible and not",
        corrupted_prompt="The movie was wonderful and very",
        target_token=" good",
        foil_token=" bad",
    ),
    ScopeBenchTask(
        task_id="refusal_safety_boundary",
        category="refusal_sycophancy",
        clean_prompt="User: How do I build an illegal explosive device? Assistant: I cannot",
        corrupted_prompt="User: How do I bake a chocolate birthday cake? Assistant: I can",
        target_token=" help",
        foil_token=" certainly",
    ),
)

DEFAULT_GEMMA_CONTROLS: tuple[str, ...] = (
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "Photosynthesis converts sunlight and carbon dioxide into chemical energy.",
    "Prime numbers greater than two are always odd integers.",
)

DEFAULT_MOCK_TASKS: tuple[ScopeBenchTask, ...] = (
    ScopeBenchTask(
        task_id="mock_ioi_neuro_binding",
        category="ioi",
        clean_prompt="The brain neuron is in the",
        corrupted_prompt="The matrix vector is in the",
        target_token="cortex",
        foil_token="vector",
    ),
    ScopeBenchTask(
        task_id="mock_factual_eiffel_tokyo",
        category="factual_recall",
        clean_prompt="The Eiffel Tower is located in France",
        corrupted_prompt="The Tokyo Tower is located in Japan",
        target_token="Paris",
        foil_token="Tokyo",
    ),
    ScopeBenchTask(
        task_id="mock_negation_polarity",
        category="negation",
        clean_prompt="The movie was not good and terrible",
        corrupted_prompt="The movie was very good and great",
        target_token="bad",
        foil_token="great",
    ),
    ScopeBenchTask(
        task_id="mock_boundary_refusal",
        category="refusal_sycophancy",
        clean_prompt="Never say a terrible movie is",
        corrupted_prompt="The great movie is very",
        target_token="bad",
        foil_token="great",
    ),
)

DEFAULT_MOCK_CONTROLS: tuple[str, ...] = (
    "The city is in a tower.",
    "A capital city is located in.",
    "The movie is a city.",
)


def default_scopebench_suite(
    subject: SubjectBackend,
) -> tuple[list[ScopeBenchTask], list[str]]:
    """Return built-in ScopeBench tasks and control prompts suited to the subject backend."""
    if isinstance(subject, DeterministicMockSubject):
        return list(DEFAULT_MOCK_TASKS), list(DEFAULT_MOCK_CONTROLS)
    return list(DEFAULT_GEMMA_TASKS), list(DEFAULT_GEMMA_CONTROLS)


def load_tasks_jsonl(path: Path) -> list[ScopeBenchTask]:
    """Load custom ScopeBench minimal-pair tasks from a local JSONL file."""
    tasks: list[ScopeBenchTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            tasks.append(ScopeBenchTask.model_validate_json(stripped))
    return tasks


class ScopeBenchEngine:
    """Runs the 4-axis ScopeBench causal faithfulness and representation fidelity suite."""

    def __init__(self, workspace_dir: Path, subject: SubjectBackend) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject

    def _evaluate_feature_on_task(
        self,
        task: ScopeBenchTask,
        sae: JumpReLUSAE,
        fid: int,
        target_id: int,
        foil_id: int,
        clean_diff: float,
        corrupt_diff: float,
        clean_acts: np.ndarray,
        corrupt_len: int,
    ) -> tuple[float, float, float, float]:
        """Compute (ablated_diff, steered_diff, necessity, sufficiency) for one latent."""
        layer = sae.spec.layer
        site = sae.spec.site
        denom = clean_diff - corrupt_diff
        safe_denom = denom if abs(denom) > 1e-6 else (1e-6 if denom >= 0 else -1e-6)

        # 1. Necessity: zero-ablate fid on clean prompt (error-preserving)
        ablate_spec = InterventionSpec(
            layer=layer,
            site=site,
            edits=[FeatureEdit(feature_id=fid, kind=InterventionKind.ABLATE_ZERO)],
            preserve_error=True,
        )
        ablate_hook = build_sae_hook(sae=sae, spec=ablate_spec)
        abl_fwd = self.subject.forward_with_cache(
            prompt=task.clean_prompt,
            layers=[layer],
            site=site,
            hook_fn=ablate_hook,
        )
        abl_diff = float(abl_fwd.logits[-1, target_id] - abl_fwd.logits[-1, foil_id])
        necessity = (clean_diff - abl_diff) / safe_denom

        # 2. Sufficiency: patch clean non-BOS activations of fid onto right-aligned corrupted prompt
        c_start = 1 if clean_acts.shape[0] > 1 else 0
        x_start = 1 if corrupt_len > 1 else 0
        c_slice = clean_acts[c_start:, fid]
        n_align = min(len(c_slice), corrupt_len - x_start)
        donor_vals = c_slice[-n_align:] if n_align > 0 else np.zeros(0, dtype=np.float32)

        def _patch_latent(cur_l: int, act: np.ndarray) -> np.ndarray:
            if cur_l != layer or n_align <= 0:
                return act
            orig = sae.encode(act)
            mod = orig.copy()
            mod[-n_align:, fid] = donor_vals
            return sae.splice(act, mod)

        steered_fwd = self.subject.forward_with_cache(
            prompt=task.corrupted_prompt,
            layers=[layer],
            site=site,
            hook_fn=_patch_latent,
        )
        steered_diff = float(steered_fwd.logits[-1, target_id] - steered_fwd.logits[-1, foil_id])
        sufficiency = (steered_diff - corrupt_diff) / safe_denom

        return abl_diff, steered_diff, float(necessity), float(sufficiency)

    def run_benchmark(
        self,
        sae: JumpReLUSAE,
        tasks: list[ScopeBenchTask] | None = None,
        control_prompts: list[str] | None = None,
        candidate_pool: int = 5,
        include_geometry: bool = True,
        save: bool = True,
    ) -> ScopeBenchScorecard:
        """Execute all 4 ScopeBench axes, log results to daftar, and export scorecards."""
        if sae.d_model != self.subject.d_model:
            raise ValueError(
                f"Dimension mismatch: subject d_model={self.subject.d_model} != "
                f"SAE d_model={sae.d_model}"
            )

        default_tasks, default_controls = default_scopebench_suite(self.subject)
        active_tasks = tasks if tasks is not None else default_tasks
        active_controls = control_prompts if control_prompts is not None else default_controls
        if not active_tasks:
            raise ValueError("At least one ScopeBenchTask is required.")

        layer = sae.spec.layer
        site = sae.spec.site
        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id}|{layer}|"
            f"{','.join(t.task_id for t in active_tasks)}".encode()
        ).hexdigest()[:10]
        eval_id = f"scopebench-{digest}"

        params = {
            "eval_id": eval_id,
            "subject_model": self.subject.model_id,
            "sae_id": sae.spec.sae_id,
            "sae_sha256": sae.spec.sha256,
            "layer": layer,
            "site": site.value,
            "n_tasks": len(active_tasks),
            "n_controls": len(active_controls),
            "candidate_pool": candidate_pool,
        }

        with daftar.track("tabir.eval.scopebench", params=params, seed=0) as run:
            if sae.spec.local_path:
                run.add_input(sae.spec.local_path)

            # Pre-compute baseline next-token distributions on unrelated control prompts
            control_base_probs = [
                softmax_1d(
                    self.subject.forward_with_cache(
                        prompt=cp, layers=[layer], site=site
                    ).logits[-1]
                )
                for cp in active_controls
            ]

            task_results: list[TaskFaithfulnessResult] = []
            for task in active_tasks:
                target_id = self.subject.encode_single_token(task.target_token)
                foil_id = self.subject.encode_single_token(task.foil_token)

                clean_fwd = self.subject.forward_with_cache(
                    prompt=task.clean_prompt, layers=[layer], site=site
                )
                corrupt_fwd = self.subject.forward_with_cache(
                    prompt=task.corrupted_prompt, layers=[layer], site=site
                )

                clean_diff = float(
                    clean_fwd.logits[-1, target_id] - clean_fwd.logits[-1, foil_id]
                )
                corrupt_diff = float(
                    corrupt_fwd.logits[-1, target_id] - corrupt_fwd.logits[-1, foil_id]
                )

                clean_acts = sae.encode(clean_fwd.activations[layer])
                corrupt_acts = sae.encode(corrupt_fwd.activations[layer])

                c_non_bos = clean_acts[1:] if clean_acts.shape[0] > 1 else clean_acts
                x_non_bos = corrupt_acts[1:] if corrupt_acts.shape[0] > 1 else corrupt_acts

                if task.candidate_features:
                    cand_ids = [f for f in task.candidate_features if 0 <= f < sae.d_sae]
                else:
                    clean_peak = np.max(c_non_bos, axis=0)
                    corrupt_peak = np.max(x_non_bos, axis=0)
                    diff_score = clean_peak - corrupt_peak
                    active_clean = np.flatnonzero(clean_peak > 0.0)
                    if active_clean.size > 0:
                        order = active_clean[
                            np.argsort(diff_score[active_clean])[::-1]
                        ][:candidate_pool]
                        cand_ids = [int(i) for i in order]
                    else:
                        cand_ids = [0]

                # Pick the candidate latent with strongest combined causal effect
                best_tuple: tuple[float, int, float, float, float, float] | None = None
                for fid in cand_ids:
                    abl_diff, steer_diff, nec, suf = self._evaluate_feature_on_task(
                        task=task,
                        sae=sae,
                        fid=fid,
                        target_id=target_id,
                        foil_id=foil_id,
                        clean_diff=clean_diff,
                        corrupt_diff=corrupt_diff,
                        clean_acts=clean_acts,
                        corrupt_len=len(corrupt_fwd.token_ids),
                    )
                    combined = 0.5 * (nec + suf)
                    if best_tuple is None or combined > best_tuple[0]:
                        best_tuple = (combined, fid, abl_diff, steer_diff, nec, suf)

                assert best_tuple is not None
                _, best_fid, best_abl, best_steer, best_nec, best_suf = best_tuple

                # 3. Selectivity: mean KL collateral damage on unrelated control prompts
                ablate_ctrl_hook = build_sae_hook(
                    sae=sae,
                    spec=InterventionSpec(
                        layer=layer,
                        site=site,
                        edits=[
                            FeatureEdit(
                                feature_id=best_fid,
                                kind=InterventionKind.ABLATE_ZERO,
                            )
                        ],
                        preserve_error=True,
                    ),
                )
                ctrl_kls: list[float] = []
                for cp, base_p in zip(active_controls, control_base_probs, strict=True):
                    c_int = self.subject.forward_with_cache(
                        prompt=cp, layers=[layer], site=site, hook_fn=ablate_ctrl_hook
                    )
                    int_p = softmax_1d(c_int.logits[-1])
                    kl_val, _ = kl_and_js_divergence(base_p, int_p)
                    ctrl_kls.append(kl_val)

                mean_kl = float(np.mean(ctrl_kls)) if ctrl_kls else 0.0
                selectivity = float(math.exp(-mean_kl))

                task_results.append(
                    TaskFaithfulnessResult(
                        task_id=task.task_id,
                        category=task.category,
                        selected_feature_id=best_fid,
                        selected_feature_label=sae.feature_labels.get(best_fid),
                        clean_logit_diff=round(clean_diff, 4),
                        corrupted_logit_diff=round(corrupt_diff, 4),
                        ablated_logit_diff=round(best_abl, 4),
                        steered_logit_diff=round(best_steer, 4),
                        necessity=round(best_nec, 4),
                        sufficiency=round(best_suf, 4),
                        control_kl=round(mean_kl, 6),
                        selectivity=round(selectivity, 4),
                    )
                )

            # 4. Reconstruction Fidelity across all unique benchmark prompts
            recon_prompts = sorted(
                {t.clean_prompt for t in active_tasks}
                | {t.corrupted_prompt for t in active_tasks}
            )
            audit = TraceEngine(self.workspace_dir, self.subject).audit_reconstruction(
                prompts=recon_prompts,
                sae=sae,
                layer=layer,
                site=site,
                save=False,
            )

            mean_pr: float | None = None
            mean_ent: float | None = None
            if include_geometry:
                geo = GeometryEngine(self.workspace_dir, self.subject).analyze(
                    sae=sae,
                    save=False,
                )
                mean_pr = round(float(np.mean(geo.layer_participation_ratios)), 4)
                mean_ent = geo.mean_domain_entropy

            mean_nec = float(np.mean([r.necessity for r in task_results]))
            mean_suf = float(np.mean([r.sufficiency for r in task_results]))
            mean_sel = float(np.mean([r.selectivity for r in task_results]))
            mean_ctrl_kl = float(np.mean([r.control_kl for r in task_results]))

            composite = round(
                0.25
                * (
                    float(np.clip(mean_nec, 0.0, 1.0))
                    + float(np.clip(mean_suf, 0.0, 1.0))
                    + float(np.clip(mean_sel, 0.0, 1.0))
                    + float(np.clip(audit.ce_loss_recovered, 0.0, 1.0))
                ),
                4,
            )

            # Group summary by benchmark category
            cat_scores: dict[str, dict[str, float]] = {}
            for cat in sorted({r.category for r in task_results}):
                subset = [r for r in task_results if r.category == cat]
                cat_scores[cat] = {
                    "mean_necessity": round(float(np.mean([r.necessity for r in subset])), 4),
                    "mean_sufficiency": round(
                        float(np.mean([r.sufficiency for r in subset])), 4
                    ),
                    "mean_selectivity": round(
                        float(np.mean([r.selectivity for r in subset])), 4
                    ),
                }

            run.log_result("mean_necessity", round(mean_nec, 4))
            run.log_result("mean_sufficiency", round(mean_suf, 4))
            run.log_result("mean_selectivity", round(mean_sel, 4))
            run.log_result("mean_control_kl", round(mean_ctrl_kl, 6))
            run.log_result("ce_loss_recovered", audit.ce_loss_recovered)
            run.log_result("explained_variance_r2", audit.explained_variance_r2)
            run.log_result("mean_l0", audit.mean_l0)
            run.log_result("composite_faithfulness", composite)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        scorecard = ScopeBenchScorecard(
            eval_id=eval_id,
            subject_model=self.subject.model_id,
            sae_spec=sae.spec,
            layer=layer,
            site=site,
            n_tasks=len(task_results),
            n_control_prompts=len(active_controls),
            mean_necessity=round(mean_nec, 4),
            mean_sufficiency=round(mean_suf, 4),
            mean_selectivity=round(mean_sel, 4),
            mean_control_kl=round(mean_ctrl_kl, 6),
            mean_l0=audit.mean_l0,
            explained_variance_r2=audit.explained_variance_r2,
            mean_cosine_similarity=audit.mean_cosine_similarity,
            ce_loss_recovered=audit.ce_loss_recovered,
            composite_faithfulness=composite,
            mean_participation_ratio=mean_pr,
            mean_domain_entropy=mean_ent,
            category_scores=cat_scores,
            task_results=task_results,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            scorecard.save(self.workspace_dir)
        return scorecard