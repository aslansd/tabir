from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import daftar

from tabir.dictionary import FeatureDictionaryStore
from tabir.embeddings import EmbeddingBackend
from tabir.interventions import InterventionEngine
from tabir.logit_lens import LogitLensEngine
from tabir.patching import ActivationPatchingEngine
from tabir.sae import JumpReLUSAE
from tabir.schema import (
    FeatureEdit,
    InterventionKind,
    InterventionSpec,
    RouterDispatchResult,
)
from tabir.subject import SubjectBackend
from tabir.tracer import TraceEngine

_QUOTED_RE = re.compile(r"['\"]([^'\"]+)['\"]")
_FEAT_ID_RE = re.compile(r"(?:feature|#)\s*#?(\d+)", re.IGNORECASE)
_VALUE_RE = re.compile(r"(?:by|to|value|=)\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)


def build_lab_tool_schemas() -> list[dict[str, Any]]:
    """Flat-parameter Ollama/OpenAI tool schemas optimized for FunctionGemma 270M."""
    return [
        {
            "type": "function",
            "function": {
                "name": "trace_prompt",
                "description": "Inspect top active SAE features and next-token predictions on a prompt.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Input prompt text."},
                        "top_k": {"type": "integer", "description": "Top features per token (1-15)."},
                    },
                    "required": ["prompt"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_features",
                "description": "Semantically search the local SAE feature dictionary by concept.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Concept or topic query."},
                        "limit": {"type": "integer", "description": "Maximum results (1-20)."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "steer_feature",
                "description": "Additively steer, clamp, or scale an SAE feature on a prompt.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Prompt to steer."},
                        "feature_id": {"type": "integer", "description": "SAE feature index."},
                        "value": {"type": "number", "description": "Steering strength or clamp value."},
                        "mode": {
                            "type": "string",
                            "enum": ["add", "clamp", "scale"],
                            "description": "Steering mode.",
                        },
                    },
                    "required": ["prompt", "feature_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ablate_feature",
                "description": "Zero- or mean-ablate an SAE feature to test causal necessity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Prompt for ablation."},
                        "feature_id": {"type": "integer", "description": "SAE feature index to ablate."},
                        "mode": {
                            "type": "string",
                            "enum": ["zero", "mean"],
                            "description": "Ablation baseline mode.",
                        },
                    },
                    "required": ["prompt", "feature_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_logit_lens",
                "description": "Project residual activations across all layers to track a target token.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Input prompt text."},
                        "target_token": {
                            "type": "string",
                            "description": "Optional target token string to track across layers.",
                        },
                    },
                    "required": ["prompt"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_activation_patch",
                "description": "Run clean vs corrupted denoising activation patching to localize causal circuits.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "clean_prompt": {"type": "string", "description": "Clean prompt."},
                        "corrupted_prompt": {"type": "string", "description": "Corrupted prompt."},
                        "target_token": {"type": "string", "description": "Target token favored by clean prompt."},
                        "foil_token": {"type": "string", "description": "Foil token favored by corrupted prompt."},
                    },
                    "required": ["clean_prompt", "corrupted_prompt", "target_token", "foil_token"],
                },
            },
        },
    ]


class RouterBackend(ABC):
    """Interface mapping natural-language lab instructions to validated tool calls."""

    model_id: str

    @abstractmethod
    def route(self, request: str, tools: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        """Return (tool_name, arguments_dict)."""


class RuleBasedMockRouter(RouterBackend):
    """Deterministic keyword/regex router for fast offline testing."""

    def __init__(self) -> None:
        self.model_id = "mock-functiongemma-router"

    def route(self, request: str, tools: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        _ = tools
        low = request.lower()
        quoted = _QUOTED_RE.findall(request)
        feat_match = _FEAT_ID_RE.search(request)
        val_match = _VALUE_RE.search(request)

        if "patch" in low:
            if len(quoted) >= 4:
                return "run_activation_patch", {
                    "clean_prompt": quoted[0],
                    "corrupted_prompt": quoted[1],
                    "target_token": quoted[2],
                    "foil_token": quoted[3],
                }
            raise ValueError(
                "Mock patch router expects 4 quoted strings: clean, corrupted, target, foil."
            )

        if "logit" in low or "lens" in low:
            prompt = quoted[0] if quoted else request
            args: dict[str, Any] = {"prompt": prompt}
            if len(quoted) >= 2:
                args["target_token"] = quoted[1]
            return "run_logit_lens", args

        if "ablate" in low or "knock out" in low:
            fid = int(feat_match.group(1)) if feat_match else 0
            prompt = quoted[0] if quoted else "The Eiffel Tower is located in France"
            mode = "mean" if "mean" in low else "zero"
            return "ablate_feature", {"prompt": prompt, "feature_id": fid, "mode": mode}

        if "steer" in low or "clamp" in low or "scale" in low:
            fid = int(feat_match.group(1)) if feat_match else 0
            val = float(val_match.group(1)) if val_match else 5.0
            mode = "clamp" if "clamp" in low else ("scale" if "scale" in low else "add")
            prompt = quoted[0] if quoted else "The Eiffel Tower is located in"
            return "steer_feature", {
                "prompt": prompt,
                "feature_id": fid,
                "value": val,
                "mode": mode,
            }

        if "search" in low or "find" in low or "features for" in low or "dictionary" in low:
            query = quoted[0] if quoted else re.sub(
                r"\b(search|find|lookup|features|feature|dictionary|for|about|related|to)\b",
                "",
                request,
                flags=re.IGNORECASE,
            ).strip(" :?.,")
            return "search_features", {"query": query or request, "limit": 5}

        prompt = quoted[0] if quoted else request
        return "trace_prompt", {"prompt": prompt, "top_k": 5}


class FunctionGemmaRouter(RouterBackend):
    """Local Ollama FunctionGemma (270M) deterministic tool-calling router."""

    def __init__(
        self,
        model: str = "functiongemma",
        host: str = "http://127.0.0.1:11434",
    ) -> None:
        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                'ollama client is required for FunctionGemma routing. '
                'Install with: pip install "tabir[ollama]"'
            ) from exc

        self.model_id = f"ollama/{model}"
        self._model = model
        self._client = ollama.Client(host=host)

    def route(self, request: str, tools: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        system_msg = (
            "You are a deterministic tool router for the tabir mechanistic interpretability "
            "workstation. Always select exactly one provided function and fill its arguments "
            "strictly from the user request."
        )
        resp = self._client.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": request},
            ],
            tools=tools,
            options={"temperature": 0.0},
        )
        tool_calls = getattr(resp.message, "tool_calls", None) or []
        if not tool_calls:
            raise ValueError(
                f"Router model {self.model_id} did not emit a tool call for request: {request!r}"
            )
        first = tool_calls[0]
        fn = first.function
        return str(fn.name), dict(fn.arguments or {})


class LabDispatcher:
    """Validates and executes routed interpretability tool calls with daftar logging."""

    def __init__(
        self,
        workspace_dir: Path,
        subject: SubjectBackend,
        sae: JumpReLUSAE,
        router: RouterBackend,
        store: FeatureDictionaryStore | None = None,
        embedder: EmbeddingBackend | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject
        self.sae = sae
        self.router = router
        self.store = store
        self.embedder = embedder

    def _validate_feature_id(self, feature_id: int) -> int:
        fid = int(feature_id)
        if not (0 <= fid < self.sae.d_sae):
            raise ValueError(
                f"feature_id {fid} out of range [0, {self.sae.d_sae - 1}] for {self.sae.spec.sae_id}."
            )
        return fid

    def handle_request(self, request: str) -> RouterDispatchResult:
        tools = build_lab_tool_schemas()
        digest = hashlib.sha256(
            f"{self.router.model_id}|{self.subject.model_id}|{request}".encode()
        ).hexdigest()[:10]
        dispatch_id = f"ask-{digest}"

        params = {
            "dispatch_id": dispatch_id,
            "router_model": self.router.model_id,
            "subject_model": self.subject.model_id,
            "sae_id": self.sae.spec.sae_id,
            "request_sha256": hashlib.sha256(request.encode("utf-8")).hexdigest(),
        }

        with daftar.track("tabir.router.dispatch", params=params, seed=0) as run:
            tool_name, args = self.router.route(request, tools)
            output: dict[str, Any]

            if tool_name == "trace_prompt":
                prompt = str(args["prompt"])
                top_k = max(1, min(int(args.get("top_k", 5)), 15))
                rep = TraceEngine(self.workspace_dir, self.subject).trace_prompt(
                    prompt=prompt,
                    sae=self.sae,
                    top_k=top_k,
                )
                output = rep.model_dump(mode="json")

            elif tool_name == "search_features":
                if self.store is None or self.embedder is None:
                    raise ValueError(
                        "Feature dictionary store and embedder are required for search_features."
                    )
                query = str(args["query"])
                limit = max(1, min(int(args.get("limit", 5)), 20))
                hits = self.store.search_text(
                    query=query,
                    embedder=self.embedder,
                    limit=limit,
                    sae_id=self.sae.spec.sae_id,
                )
                output = {"query": query, "hits": [h.model_dump(mode="json") for h in hits]}

            elif tool_name == "steer_feature":
                prompt = str(args["prompt"])
                fid = self._validate_feature_id(int(args["feature_id"]))
                val = float(args.get("value", 5.0))
                mode = str(args.get("mode", "add"))
                kind_map = {
                    "add": InterventionKind.ADD,
                    "clamp": InterventionKind.CLAMP,
                    "scale": InterventionKind.SCALE,
                }
                if mode not in kind_map:
                    raise ValueError(f"Unsupported steer mode: {mode}")
                spec = InterventionSpec(
                    layer=self.sae.spec.layer,
                    site=self.sae.spec.site,
                    edits=[FeatureEdit(feature_id=fid, kind=kind_map[mode], value=val)],
                    preserve_error=True,
                )
                rep = InterventionEngine(self.workspace_dir, self.subject).run_intervention(
                    prompt=prompt,
                    sae=self.sae,
                    spec=spec,
                )
                output = rep.model_dump(mode="json")

            elif tool_name == "ablate_feature":
                prompt = str(args["prompt"])
                fid = self._validate_feature_id(int(args["feature_id"]))
                mode = str(args.get("mode", "zero"))
                if mode not in ("zero", "mean"):
                    raise ValueError(f"Unsupported ablate mode: {mode}")
                kind = (
                    InterventionKind.ABLATE_ZERO
                    if mode == "zero"
                    else InterventionKind.ABLATE_MEAN
                )
                spec = InterventionSpec(
                    layer=self.sae.spec.layer,
                    site=self.sae.spec.site,
                    edits=[FeatureEdit(feature_id=fid, kind=kind, value=0.0)],
                    preserve_error=True,
                )
                rep = InterventionEngine(self.workspace_dir, self.subject).run_intervention(
                    prompt=prompt,
                    sae=self.sae,
                    spec=spec,
                )
                output = rep.model_dump(mode="json")

            elif tool_name == "run_logit_lens":
                prompt = str(args["prompt"])
                target = str(args.get("target_token", "")).strip() or None
                rep = LogitLensEngine(self.workspace_dir, self.subject).inspect(
                    prompt=prompt,
                    target_token=target,
                )
                output = rep.model_dump(mode="json")

            elif tool_name == "run_activation_patch":
                rep = ActivationPatchingEngine(self.workspace_dir, self.subject).patch_grid(
                    clean_prompt=str(args["clean_prompt"]),
                    corrupted_prompt=str(args["corrupted_prompt"]),
                    target_token=str(args["target_token"]),
                    foil_token=str(args["foil_token"]),
                    sae=self.sae,
                )
                output = rep.model_dump(mode="json")

            else:
                raise ValueError(f"Unknown dispatched tool: {tool_name!r}")

            run.log_result("tool_name", tool_name)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        return RouterDispatchResult(
            dispatch_id=dispatch_id,
            request=request,
            router_model=self.router.model_id,
            tool_name=tool_name,
            arguments=args,
            output=output,
            daftar_run_id=str(run_id) if run_id else None,
        )