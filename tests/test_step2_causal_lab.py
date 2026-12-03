from __future__ import annotations

from pathlib import Path

from tabir.interventions import InterventionEngine
from tabir.logit_lens import LogitLensEngine
from tabir.patching import ActivationPatchingEngine
from tabir.schema import FeatureEdit, HookSite, InterventionKind, InterventionSpec
from tabir.subject import DeterministicMockSubject


def test_steering_flips_prediction_and_ablation_reduces_target(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    engine = InterventionEngine(workspace_dir=ws, subject=subject)

    # 1. Steer a France prompt toward Japan (feature #1 = geography_japan)
    steer_spec = InterventionSpec(
        layer=3,
        site=HookSite.RESID_POST,
        edits=[FeatureEdit(feature_id=1, kind=InterventionKind.ADD, value=8.0)],
        preserve_error=True,
    )
    steer_rep = engine.run_intervention(
        prompt="The Eiffel Tower is located in",
        sae=sae,
        spec=steer_spec,
        max_new_tokens=3,
    )
    assert steer_rep.daftar_run_id is not None
    assert steer_rep.kl_divergence > 0.1
    assert steer_rep.intervened_top_tokens[0].token_str in ("Tokyo", "Japan")
    assert steer_rep.intervened_completion != steer_rep.baseline_completion
    assert (ws / "interventions" / f"{steer_rep.intervention_id}.json").exists()

    # 2. Zero-ablate geography_france (feature #0) on the France prompt
    ablate_spec = InterventionSpec(
        layer=3,
        site=HookSite.RESID_POST,
        edits=[FeatureEdit(feature_id=0, kind=InterventionKind.ABLATE_ZERO)],
        preserve_error=True,
    )
    ablate_rep = engine.run_intervention(
        prompt="The Eiffel Tower is located in France",
        sae=sae,
        spec=ablate_spec,
    )
    demoted_toks = {d.token_str for d in ablate_rep.demoted_tokens[:3]}
    assert "Paris" in demoted_toks or "France" in demoted_toks


def test_logit_lens_tracks_layers_and_reflects_steering(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    lens = LogitLensEngine(workspace_dir=ws, subject=subject)

    # Clean vs. steered Logit Lens tracking "Tokyo" while steering feature #1 at layer 3
    spec = InterventionSpec(
        layer=3,
        edits=[FeatureEdit(feature_id=1, kind=InterventionKind.CLAMP, value=9.0)],
    )
    rep = lens.inspect(
        prompt="The Eiffel Tower is located in",
        position=-1,
        target_token="Tokyo",
        sae=sae,
        intervention=spec,
    )
    assert rep.daftar_run_id is not None
    assert len(rep.layers) == subject.n_layers
    assert rep.baseline_layers is not None

    # Before layer 3, baseline and intervened probabilities must be identical
    assert rep.layers[0].target_token_prob == rep.baseline_layers[0].target_token_prob
    assert rep.layers[2].target_token_prob == rep.baseline_layers[2].target_token_prob

    # At and after layer 3, steering must strongly boost P("Tokyo")
    assert (rep.layers[3].target_token_prob or 0.0) > (
        rep.baseline_layers[3].target_token_prob or 0.0
    )
    assert (rep.layers[-1].target_token_prob or 0.0) > 0.2
    assert (rep.layers[-1].target_token_rank or 99) <= 2
    assert (ws / "logit_lens" / f"{rep.lens_id}.json").exists()


def test_activation_patching_localizes_entity_and_sae_feature(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    patcher = ActivationPatchingEngine(workspace_dir=ws, subject=subject)

    # Denoising sweep + single-latent SAE feature patching
    rep = patcher.patch_grid(
        clean_prompt="The Eiffel Tower is located in",
        corrupted_prompt="The Tokyo Tower is located in",
        target_token="Paris",
        foil_token="Tokyo",
        mode="denoising",
        sae=sae,
        top_k_features=6,
    )
    assert rep.daftar_run_id is not None
    assert rep.clean_logit_diff > rep.corrupted_logit_diff + 0.5
    assert len(rep.grid) == subject.n_layers * len(rep.tokens_clean)

    # Peak cell should achieve strong positive recovery
    best_cell = max(rep.grid, key=lambda c: c.recovery)
    assert best_cell.recovery > 0.4

    # Feature-level patching at layer 3 must surface geography_france (#0) or geography_japan (#1)
    top_feat_ids = [f.feature_id for f in rep.top_sae_features[:2]]
    assert 0 in top_feat_ids or 1 in top_feat_ids
    assert rep.top_sae_features[0].recovery > 0.25

    # Noising sweep must also run cleanly and disrupt the clean logit diff
    noising_rep = patcher.patch_grid(
        clean_prompt="The Eiffel Tower is located in",
        corrupted_prompt="The Tokyo Tower is located in",
        target_token="Paris",
        foil_token="Tokyo",
        mode="noising",
    )
    assert max(c.recovery for c in noising_rep.grid) > 0.4
    assert (ws / "patching" / f"{rep.patch_id}.json").exists()