from __future__ import annotations

from pathlib import Path

import numpy as np

from tabir.evals import ScopeBenchEngine
from tabir.geometry import GeometryEngine, linear_cka, participation_ratio
from tabir.schema import FeatureEdit, HookSite, InterventionKind, InterventionSpec
from tabir.subject import DeterministicMockSubject


def test_linear_cka_invariances_and_participation_ratio() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(32, 16))
    q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(16, 16)))

    # Linear CKA is strictly 1.0 under self, orthogonal rotation, and isotropic scaling
    assert np.isclose(linear_cka(x, x), 1.0, atol=1e-6)
    assert np.isclose(linear_cka(x, 3.5 * (x @ q)), 1.0, atol=1e-6)

    # Independent random matrix has substantially lower CKA
    y_rand = rng.normal(0.0, 1.0, size=(32, 16))
    assert linear_cka(x, y_rand) < 0.7

    # Rank-1 signal has Participation Ratio == 1.0; isotropic k-dim signal has PR ~ k
    u = rng.normal(0.0, 1.0, size=(40, 1))
    v = rng.normal(0.0, 1.0, size=(1, 12))
    assert np.isclose(participation_ratio(u @ v), 1.0, atol=1e-5)

    # Orthonormal rows have equal singular values -> PR == exact rank (4.0)
    ortho, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(16, 4)))
    assert np.isclose(participation_ratio(ortho), 4.0, atol=0.35)


def test_geometry_engine_cka_drift_and_polysemanticity(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    engine = GeometryEngine(workspace_dir=ws, subject=subject)

    spec = InterventionSpec(
        layer=3,
        site=HookSite.RESID_POST,
        edits=[FeatureEdit(feature_id=1, kind=InterventionKind.SCALE, value=6.0)],
    )
    report = engine.analyze(sae=sae, intervention=spec, top_n_features=6)

    assert report.daftar_run_id is not None
    assert len(report.layer_participation_ratios) == subject.n_layers
    assert all(pr > 1.0 for pr in report.layer_participation_ratios)
    assert len(report.layer_cka_matrix) == subject.n_layers

    # Before steering layer 3, baseline vs steered CKA must be identically 1.0
    assert report.steered_cka_by_layer is not None
    assert np.isclose(report.steered_cka_by_layer[0], 1.0, atol=1e-4)
    assert np.isclose(report.steered_cka_by_layer[2], 1.0, atol=1e-4)
    # At and after layer 3, token-dependent scaling introduces measurable drift
    assert report.steered_cka_by_layer[3] < 0.99
    assert report.steered_cka_by_layer[-1] < 0.99

    assert report.mean_domain_entropy is not None
    assert 0.0 <= report.mean_domain_entropy <= 1.0
    assert len(report.monosemantic_features) > 0
    assert (ws / "geometry" / f"{report.geometry_id}.json").exists()


def test_scopebench_4_axis_faithfulness_and_exports(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    engine = ScopeBenchEngine(workspace_dir=ws, subject=subject)

    scorecard = engine.run_benchmark(sae=sae, candidate_pool=5, include_geometry=True)

    assert scorecard.daftar_run_id is not None
    assert scorecard.n_tasks == 4
    assert set(scorecard.category_scores.keys()) == {
        "ioi",
        "factual_recall",
        "negation",
        "refusal_sycophancy",
    }

    # On the clean mock circuit, all 4 axes should be strongly positive
    assert scorecard.mean_necessity > 0.25
    assert scorecard.mean_sufficiency > 0.25
    assert 0.5 < scorecard.mean_selectivity <= 1.0
    assert scorecard.ce_loss_recovered > 0.5
    assert scorecard.composite_faithfulness > 0.5

    # Both JSON and Markdown scorecards are persisted
    assert (ws / "evals" / f"{scorecard.eval_id}.json").exists()
    md_path = ws / "evals" / f"{scorecard.eval_id}.md"
    assert md_path.exists()
    assert "4-Axis Causal Faithfulness Summary" in md_path.read_text(encoding="utf-8")