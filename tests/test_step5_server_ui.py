from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from tabir.autointerp import AutoInterpEngine, DeterministicMockExplainer
from tabir.dictionary import FeatureDictionaryStore
from tabir.embeddings import DeterministicMockEmbedder
from tabir.router import RuleBasedMockRouter
from tabir.schema import HookSite
from tabir.server import WorkstationState, create_app
from tabir.subject import DeterministicMockSubject

_EXTERNAL_TAG_RE = re.compile(r"<(?:script|link)\b[^>]+https?://", re.IGNORECASE)


def _build_test_client(tmp_path: Path) -> TestClient:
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

    state = WorkstationState(
        workspace_dir=ws,
        subject=subject,
        sae=sae,
        layer=3,
        site=HookSite.RESID_POST,
        embedder=embedder,
        store=store,
        router=RuleBasedMockRouter(),
    )
    return TestClient(create_app(state))


def test_ui_is_zero_cdn_and_status_endpoints_work(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "tabir" in res_html.text
    assert _EXTERNAL_TAG_RE.search(res_html.text) is None
    assert "http://" not in res_html.text
    assert "https://" not in res_html.text

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    status = res_status.json()
    assert status["subject_model"] == "mock-gemma3-micro"
    assert status["indexed_features"] == 4


def test_workstation_api_end_to_end_causal_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # 1. Trace
    r_trace = client.post("/api/trace", json={"prompt": "The Eiffel Tower is located in", "top_k": 5})
    assert r_trace.status_code == 200
    assert r_trace.json()["trace_id"].startswith("trace-")

    # 2. Causal steering intervention
    r_int = client.post(
        "/api/intervene",
        json={
            "prompt": "The Eiffel Tower is located in",
            "feature_id": 1,
            "kind": "add",
            "value": 8.0,
            "max_new_tokens": 3,
        },
    )
    assert r_int.status_code == 200
    assert r_int.json()["kl_divergence"] > 0.1

    # Invalid feature_id returns HTTP 400
    r_bad = client.post(
        "/api/intervene",
        json={"prompt": "The Eiffel Tower", "feature_id": 99999, "kind": "add", "value": 1.0},
    )
    assert r_bad.status_code == 400

    # 3. Logit Lens with steered overlay
    r_lens = client.post(
        "/api/logit-lens",
        json={
            "prompt": "The Eiffel Tower is located in",
            "target_token": "Tokyo",
            "feature_id": 1,
            "kind": "clamp",
            "value": 9.0,
        },
    )
    assert r_lens.status_code == 200
    assert len(r_lens.json()["layers"]) == 6
    assert r_lens.json()["baseline_layers"] is not None

    # 4. Activation Patching + SAE latents
    r_patch = client.post(
        "/api/patch",
        json={
            "clean_prompt": "The Eiffel Tower is located in",
            "corrupted_prompt": "The Tokyo Tower is located in",
            "target_token": "Paris",
            "foil_token": "Tokyo",
            "with_sae": True,
        },
    )
    assert r_patch.status_code == 200
    assert len(r_patch.json()["top_sae_features"]) >= 1

    # 5. Semantic Feature Search + Ask router
    r_search = client.post("/api/search-features", json={"query": "france paris", "limit": 3})
    assert r_search.status_code == 200
    assert len(r_search.json()["hits"]) >= 1

    r_ask = client.post(
        "/api/ask",
        json={"request": "Search features for 'france'"},
    )
    assert r_ask.status_code == 200
    assert r_ask.json()["tool_name"] == "search_features"

    # 6. Geometry, ScopeBench Eval, and Artifacts listing
    r_geo = client.post(
        "/api/geometry",
        json={"feature_id": 1, "kind": "scale", "value": 6.0},
    )
    assert r_geo.status_code == 200
    assert r_geo.json()["steered_cka_by_layer"][3] < 0.99

    r_eval = client.post("/api/eval", json={"candidate_pool": 4, "include_geometry": True})
    assert r_eval.status_code == 200
    assert r_eval.json()["composite_faithfulness"] > 0.5

    r_art = client.get("/api/artifacts")
    assert r_art.status_code == 200
    kinds = {a["kind"] for a in r_art.json()["artifacts"]}
    assert {"traces", "interventions", "logit_lens", "patching", "geometry", "evals"} <= kinds