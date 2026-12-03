from __future__ import annotations

from pathlib import Path

from tabir.autointerp import AutoInterpEngine, DeterministicMockExplainer
from tabir.dictionary import FeatureDictionaryStore, load_cached_labels
from tabir.embeddings import DeterministicMockEmbedder
from tabir.router import LabDispatcher, RuleBasedMockRouter
from tabir.subject import DeterministicMockSubject


def test_autointerp_and_lancedb_feature_dictionary_roundtrip(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    embedder = DeterministicMockEmbedder(dim=256)
    store = FeatureDictionaryStore(workspace_dir=ws, dim=256)

    engine = AutoInterpEngine(
        workspace_dir=ws,
        subject=subject,
        explainer=DeterministicMockExplainer(),
    )
    report = engine.explain_features(
        sae=sae,
        feature_ids=[0, 1, 2, 3, 6, 7],
        store=store,
        embedder=embedder,
    )

    assert report.daftar_run_id is not None
    assert report.n_features_explained == 6
    assert (ws / "autointerp" / f"{report.autointerp_id}.json").exists()
    assert store.count_rows() == 6

    # Re-indexing the same records must be idempotent (no duplicate rows)
    n_upserted, _ = store.upsert_records(report.records, embedder=embedder)
    assert n_upserted == 6
    assert store.count_rows() == 6

    # Labels are persisted to the lightweight JSON cache
    cached = load_cached_labels(ws, sae.spec.sae_id)
    assert cached[0] == "geography_france"
    assert cached[2] == "negation_operator"

    # Semantic search retrieves the exact concept feature at top-2
    hits_france = store.search_text("geography france paris eiffel", embedder=embedder, limit=3)
    assert hits_france
    assert 0 in [h.feature_id for h in hits_france[:2]]

    hits_neg = store.search_text("negation not never", embedder=embedder, limit=3)
    assert hits_neg
    assert 2 in [h.feature_id for h in hits_neg[:2]]

    # Neighbor feature search excludes the reference feature itself
    neighbors = store.search_similar_feature(sae_id=sae.spec.sae_id, feature_id=0, limit=3)
    assert len(neighbors) == 3
    assert all(n.feature_id != 0 for n in neighbors)


def test_lab_dispatcher_routes_and_executes_all_tools(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    subject = DeterministicMockSubject(n_layers=6, d_model=64, seed=0)
    sae = subject.build_mock_sae(layer=3, d_sae=128)
    embedder = DeterministicMockEmbedder(dim=256)
    store = FeatureDictionaryStore(workspace_dir=ws, dim=256)

    AutoInterpEngine(ws, subject, DeterministicMockExplainer()).explain_features(
        sae=sae,
        feature_ids=[0, 1, 2, 3],
        store=store,
        embedder=embedder,
    )

    dispatcher = LabDispatcher(
        workspace_dir=ws,
        subject=subject,
        sae=sae,
        router=RuleBasedMockRouter(),
        store=store,
        embedder=embedder,
    )

    r_search = dispatcher.handle_request("Search features for 'france paris'")
    assert r_search.tool_name == "search_features"
    assert r_search.daftar_run_id is not None
    assert len(r_search.output["hits"]) >= 1

    r_steer = dispatcher.handle_request(
        "Steer feature 1 by 8.0 on 'The Eiffel Tower is located in'"
    )
    assert r_steer.tool_name == "steer_feature"
    assert r_steer.output["kl_divergence"] > 0.1

    r_ablate = dispatcher.handle_request(
        "Ablate feature 0 on 'The Eiffel Tower is located in France'"
    )
    assert r_ablate.tool_name == "ablate_feature"
    assert r_ablate.output["intervention_id"].startswith("int-")

    r_lens = dispatcher.handle_request(
        "Run logit lens on 'The Eiffel Tower is located in' targeting 'Paris'"
    )
    assert r_lens.tool_name == "run_logit_lens"
    assert len(r_lens.output["layers"]) == subject.n_layers

    r_patch = dispatcher.handle_request(
        "Patch 'The Eiffel Tower is located in' vs 'The Tokyo Tower is located in' "
        "target 'Paris' foil 'Tokyo'"
    )
    assert r_patch.tool_name == "run_activation_patch"
    assert r_patch.output["patch_id"].startswith("patch-")