from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from tabir import __version__
from tabir.dictionary import FeatureDictionaryStore
from tabir.embeddings import EmbeddingBackend
from tabir.evals import ScopeBenchEngine
from tabir.geometry import GeometryEngine
from tabir.interventions import InterventionEngine
from tabir.logit_lens import LogitLensEngine
from tabir.patching import ActivationPatchingEngine
from tabir.router import LabDispatcher, RouterBackend
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeatureEdit,
    HookSite,
    InterventionKind,
    InterventionSpec,
)
from tabir.subject import SubjectBackend
from tabir.tracer import TraceEngine

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class WorkstationState:
    """Shared runtime state for the local tabir workstation server."""

    workspace_dir: Path
    subject: SubjectBackend
    sae: JumpReLUSAE
    layer: int
    site: HookSite = HookSite.RESID_POST
    embedder: EmbeddingBackend | None = None
    store: FeatureDictionaryStore | None = None
    router: RouterBackend | None = None
    hook_lock: threading.Lock = field(default_factory=threading.Lock)


class TraceRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)


class InterveneRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    feature_id: int = Field(..., ge=0)
    kind: InterventionKind = InterventionKind.ADD
    value: float = 5.0
    positions: list[int] | None = None
    preserve_error: bool = True
    max_new_tokens: int = Field(default=0, ge=0, le=64)
    top_k: int = Field(default=8, ge=1, le=20)


class LogitLensRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    target_token: str | None = None
    position: int = -1
    top_k: int = Field(default=5, ge=1, le=15)
    feature_id: int | None = Field(default=None, ge=0)
    kind: InterventionKind = InterventionKind.ADD
    value: float = 0.0


class PatchRequest(BaseModel):
    clean_prompt: str = Field(..., min_length=1, max_length=4000)
    corrupted_prompt: str = Field(..., min_length=1, max_length=4000)
    target_token: str = Field(..., min_length=1)
    foil_token: str = Field(..., min_length=1)
    mode: Literal["denoising", "noising"] = "denoising"
    with_sae: bool = True
    top_k_features: int = Field(default=8, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=8, ge=1, le=25)
    sae_only: bool = True


class AskRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=1000)


class GeometryRequest(BaseModel):
    feature_id: int | None = Field(default=None, ge=0)
    kind: InterventionKind = InterventionKind.SCALE
    value: float = 6.0
    top_n_features: int = Field(default=6, ge=1, le=20)


class EvalRequest(BaseModel):
    candidate_pool: int = Field(default=5, ge=1, le=15)
    include_geometry: bool = True


def _list_recent_artifacts(workspace_dir: Path, limit: int = 30) -> list[dict[str, Any]]:
    buckets = ("traces", "interventions", "logit_lens", "patching", "autointerp", "geometry", "evals")
    found: list[tuple[float, dict[str, Any]]] = []
    for bucket in buckets:
        folder = workspace_dir / bucket
        if not folder.exists():
            continue
        for path in folder.glob("*.json"):
            stat = path.stat()
            found.append(
                (
                    stat.st_mtime,
                    {
                        "kind": bucket,
                        "id": path.stem,
                        "path": str(path),
                        "bytes": stat.st_size,
                    },
                )
            )
    found.sort(key=lambda item: item[0], reverse=True)
    return [entry for _mtime, entry in found[:limit]]


def create_app(state: WorkstationState) -> Any:
    """Create the localhost FastAPI app serving both the REST API and zero-CDN Web UI."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
    except ImportError as exc:
        raise ImportError(
            'FastAPI and uvicorn are required for the workstation UI. '
            'Install with: pip install "tabir[api]"'
        ) from exc

    api = FastAPI(
        title="tabir — Causal Mechanistic Interpretability Workstation",
        version=__version__,
    )

    @api.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Workstation UI asset missing.")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "subject_model": state.subject.model_id,
            "sae_id": state.sae.spec.sae_id,
        }

    @api.get("/api/status")
    def status() -> dict[str, Any]:
        indexed_rows = state.store.count_rows() if state.store is not None else 0
        return {
            "version": __version__,
            "subject_model": state.subject.model_id,
            "device": state.subject.device,
            "n_layers": state.subject.n_layers,
            "d_model": state.subject.d_model,
            "layer": state.layer,
            "site": state.site.value,
            "sae": state.sae.spec.model_dump(mode="json"),
            "indexed_features": indexed_rows,
            "embedder_model": state.embedder.model_id if state.embedder is not None else None,
            "router_model": state.router.model_id if state.router is not None else None,
            "workspace_dir": str(state.workspace_dir),
        }

    @api.post("/api/trace")
    def api_trace(req: TraceRequest) -> dict[str, Any]:
        try:
            with state.hook_lock:
                bundle = TraceEngine(state.workspace_dir, state.subject).trace_prompt(
                    prompt=req.prompt,
                    sae=state.sae,
                    layer=state.layer,
                    site=state.site,
                    top_k=req.top_k,
                )
            return bundle.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/intervene")
    def api_intervene(req: InterveneRequest) -> dict[str, Any]:
        spec = InterventionSpec(
            layer=state.layer,
            site=state.site,
            edits=[
                FeatureEdit(
                    feature_id=req.feature_id,
                    kind=req.kind,
                    value=req.value,
                    positions=req.positions,
                )
            ],
            preserve_error=req.preserve_error,
        )
        try:
            with state.hook_lock:
                report = InterventionEngine(state.workspace_dir, state.subject).run_intervention(
                    prompt=req.prompt,
                    sae=state.sae,
                    spec=spec,
                    top_k=req.top_k,
                    max_new_tokens=req.max_new_tokens,
                )
            return report.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/logit-lens")
    def api_logit_lens(req: LogitLensRequest) -> dict[str, Any]:
        spec: InterventionSpec | None = None
        if req.feature_id is not None:
            spec = InterventionSpec(
                layer=state.layer,
                site=state.site,
                edits=[
                    FeatureEdit(
                        feature_id=req.feature_id,
                        kind=req.kind,
                        value=req.value,
                    )
                ],
                preserve_error=True,
            )
        try:
            with state.hook_lock:
                report = LogitLensEngine(state.workspace_dir, state.subject).inspect(
                    prompt=req.prompt,
                    position=req.position,
                    target_token=req.target_token.strip() if req.target_token else None,
                    top_k=req.top_k,
                    sae=state.sae if spec is not None else None,
                    intervention=spec,
                )
            return report.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/patch")
    def api_patch(req: PatchRequest) -> dict[str, Any]:
        try:
            with state.hook_lock:
                report = ActivationPatchingEngine(state.workspace_dir, state.subject).patch_grid(
                    clean_prompt=req.clean_prompt,
                    corrupted_prompt=req.corrupted_prompt,
                    target_token=req.target_token,
                    foil_token=req.foil_token,
                    site=state.site,
                    mode=req.mode,
                    sae=state.sae if req.with_sae else None,
                    top_k_features=req.top_k_features,
                )
            return report.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/search-features")
    def api_search_features(req: SearchRequest) -> dict[str, Any]:
        if state.store is None or state.embedder is None:
            raise HTTPException(
                status_code=503,
                detail="Semantic feature dictionary is not configured (install tabir[search]).",
            )
        hits = state.store.search_text(
            query=req.query,
            embedder=state.embedder,
            limit=req.limit,
            sae_id=state.sae.spec.sae_id if req.sae_only else None,
        )
        return {
            "query": req.query,
            "hits": [h.model_dump(mode="json") for h in hits],
        }

    @api.post("/api/ask")
    def api_ask(req: AskRequest) -> dict[str, Any]:
        if state.router is None:
            raise HTTPException(
                status_code=503,
                detail="Lab router is not configured.",
            )
        dispatcher = LabDispatcher(
            workspace_dir=state.workspace_dir,
            subject=state.subject,
            sae=state.sae,
            router=state.router,
            store=state.store,
            embedder=state.embedder,
        )
        try:
            with state.hook_lock:
                res = dispatcher.handle_request(req.request)
            return res.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/geometry")
    def api_geometry(req: GeometryRequest) -> dict[str, Any]:
        spec: InterventionSpec | None = None
        if req.feature_id is not None:
            spec = InterventionSpec(
                layer=state.layer,
                site=state.site,
                edits=[FeatureEdit(feature_id=req.feature_id, kind=req.kind, value=req.value)],
                preserve_error=True,
            )
        try:
            with state.hook_lock:
                report = GeometryEngine(state.workspace_dir, state.subject).analyze(
                    sae=state.sae,
                    intervention=spec,
                    top_n_features=req.top_n_features,
                )
            return report.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/eval")
    def api_eval(req: EvalRequest) -> dict[str, Any]:
        try:
            with state.hook_lock:
                scorecard = ScopeBenchEngine(state.workspace_dir, state.subject).run_benchmark(
                    sae=state.sae,
                    candidate_pool=req.candidate_pool,
                    include_geometry=req.include_geometry,
                )
            return scorecard.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/artifacts")
    def api_artifacts(limit: int = 30) -> dict[str, Any]:
        clamped = max(1, min(limit, 100))
        return {"artifacts": _list_recent_artifacts(state.workspace_dir, limit=clamped)}

    return api