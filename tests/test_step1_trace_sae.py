from __future__ import annotations

from pathlib import Path

import numpy as np

from tabir.sae import JumpReLUSAE
from tabir.schema import HookSite, TraceBundle
from tabir.subject import DeterministicMockSubject
from tabir.tracer import TraceEngine


def test_jumprelu_sae_math_roundtrip_and_error_preserving_splice(tmp_path: Path) -> None:
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128, threshold=0.25)

    # Save and reload via .npz
    saved = sae.save_npz(tmp_path / "mock_sae")
    reloaded = JumpReLUSAE.from_path(saved)
    assert reloaded.d_model == 64
    assert reloaded.d_sae == 128
    assert reloaded.feature_labels[0] == "geography_france"

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(5, 64)).astype(np.float32)
    acts, _x_hat = reloaded.reconstruct(x)

    # JumpReLU outputs must be strictly non-negative and sparse
    assert np.all(acts >= 0.0)
    assert np.mean(acts > 0.0) < 0.5

    # Error-preserving splice with unmodified acts must recover x identically
    spliced_identity = reloaded.splice(x, acts)
    np.testing.assert_allclose(spliced_identity, x, atol=1e-5)

    # Modifying feature 0 must shift x purely along decoder direction w_dec[0]
    mod_acts = acts.copy()
    mod_acts[:, 0] += 3.0
    spliced_shifted = reloaded.splice(x, mod_acts)    
    expected_delta = np.broadcast_to(3.0 * reloaded.w_dec[0], x.shape)
    np.testing.assert_allclose(spliced_shifted - x, expected_delta, atol=1e-4)


def test_mock_trace_extracts_concept_features_and_logs_daftar(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)

    engine = TraceEngine(workspace_dir=ws, subject=subject)
    bundle = engine.trace_prompt(
        prompt="The Eiffel Tower is in France",
        sae=sae,
        layer=3,
        site=HookSite.RESID_POST,
        top_k=5,
    )

    assert bundle.daftar_run_id is not None
    assert len(bundle.tokens) == 7  # <bos> + 6 words
    assert bundle.reconstruction_metrics["explained_variance_r2"] > 0.7

    # Token "France" should strongly activate feature #0 (geography_france)
    france_tok = bundle.tokens[-1]
    assert france_tok.token_str == "France"
    top_ids = [f.feature_id for f in france_tok.top_features]
    assert 0 in top_ids

    # Persisted JSON round-trip
    saved_path = ws / "traces" / f"{bundle.trace_id}.json"
    assert saved_path.exists()
    loaded = TraceBundle.model_validate_json(saved_path.read_text(encoding="utf-8"))
    assert loaded.trace_id == bundle.trace_id


def test_reconstruction_audit_computes_r2_l0_and_ce_recovery(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)

    engine = TraceEngine(workspace_dir=ws, subject=subject)
    report = engine.audit_reconstruction(
        prompts=[
            "The Eiffel Tower is located in France.",
            "The movie was not good and very bad.",
        ],
        sae=sae,
        layer=3,
    )

    assert report.daftar_run_id is not None
    assert report.total_tokens > 10
    assert report.mean_l0 > 0.0
    assert report.explained_variance_r2 > 0.7
    assert report.mean_cosine_similarity > 0.8
    assert report.ce_loss_recovered > 0.5
    assert (ws / "audits" / f"{report.audit_id}.json").exists()