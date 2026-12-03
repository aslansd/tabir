from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tabir.sae import JumpReLUSAE
from tabir.schema import HookSite, SAECheckpointSpec

ActivationHookFn = Callable[[int, np.ndarray], np.ndarray]

_TOKEN_SPLIT_RE = re.compile(r"\S+")

# Concept dictionary embedded into DeterministicMockSubject for interpretable offline tests
MOCK_CONCEPTS: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("geography_france", ("france", "paris", "eiffel", "louvre", "seine")),
    1: ("geography_japan", ("japan", "tokyo", "kyoto", "fuji", "osaka")),
    2: ("negation_operator", ("not", "never", "no", "neither", "without")),
    3: ("positive_sentiment", ("good", "great", "excellent", "wonderful", "love")),
    4: ("negative_sentiment", ("bad", "terrible", "awful", "horrible", "hate")),
    5: ("capital_relation", ("capital", "located", "city", "tower")),
    6: ("science_neuro", ("neuron", "cortex", "synapse", "brain", "eeg", "mri")),
    7: ("math_reasoning", ("sum", "integral", "matrix", "vector", "theorem")),
}

_MOCK_BASE_VOCAB: tuple[str, ...] = (
    "<bos>",
    "the",
    "is",
    "in",
    "of",
    "a",
    "to",
    "and",
    "was",
    "very",
    "Paris",
    "France",
    "Eiffel",
    "Tower",
    "capital",
    "located",
    "Tokyo",
    "Japan",
    "not",
    "never",
    "good",
    "bad",
    "great",
    "terrible",
    "movie",
    "brain",
    "cortex",
    "neuron",
    "matrix",
    "vector",
    "city",
    ".",
)


@dataclass
class ForwardOutput:
    """Result of one hooked forward pass on a subject model."""

    token_ids: list[int]
    token_strs: list[str]
    logits: np.ndarray  # [seq_len, vocab_size]
    activations: dict[int, np.ndarray]  # layer -> [seq_len, d_model]
    ce_loss: float


def compute_next_token_ce(logits: np.ndarray, token_ids: list[int]) -> float:
    """Mean next-token cross-entropy loss (nats) across positions 0..T-2."""
    if len(token_ids) < 2:
        return 0.0
    pred = np.asarray(logits[:-1], dtype=np.float64)
    targets = np.asarray(token_ids[1:], dtype=np.int64)
    shifted = pred - np.max(pred, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    losses = -log_probs[np.arange(len(targets)), targets]
    return float(np.mean(losses))


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x)).astype(np.float64)


class SubjectBackend(ABC):
    """Unified hook interface for local subject language models."""

    model_id: str
    n_layers: int
    d_model: int
    device: str

    @abstractmethod
    def decode_token(self, token_id: int) -> str:
        """Decode a single vocabulary ID into display text."""

    @abstractmethod
    def encode_single_token(self, text: str) -> int:
        """Resolve a target/foil token string to a single vocabulary ID."""

    @abstractmethod
    def project_to_logits(self, residual: np.ndarray) -> np.ndarray:
        """Project residual-stream vectors [..., d_model] through norm + unembedding."""

    @abstractmethod
    def forward_with_cache(
        self,
        prompt: str,
        layers: list[int],
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> ForwardOutput:
        """Run a forward pass, capturing requested layers and applying an optional hook."""

    @abstractmethod
    def generate_with_hook(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        layers: list[int] | None = None,
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> str:
        """Run greedy autoregressive decoding with an optional activation hook."""


class DeterministicMockSubject(SubjectBackend):
    """Zero-weight deterministic residual-stream model for sub-second offline tests.

    Concept basis vectors occupy the leading orthogonal coordinates of the 64-d
    residual stream so SAE decomposition, steering, ablation, and patching behave
    faithfully and deterministically without loading multi-GB checkpoints.
    """

    def __init__(self, n_layers: int = 6, d_model: int = 64, seed: int = 0) -> None:
        self.model_id = "mock-gemma3-micro"
        self.n_layers = n_layers
        self.d_model = d_model
        self.device = "cpu"

        self._vocab = list(_MOCK_BASE_VOCAB)
        self._tok2id = {tok.lower(): idx for idx, tok in enumerate(self._vocab)}
        self._vocab_size = len(self._vocab)

        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_model, d_model)))
        self.concept_basis = q.astype(np.float32)  # [d_model, d_model]

        self._embed = (rng.normal(0.0, 0.15, size=(self._vocab_size, d_model))).astype(
            np.float32
        )
        for tok_idx, tok in enumerate(self._vocab):
            low = tok.lower()
            for concept_id, (_name, keywords) in MOCK_CONCEPTS.items():
                if low in keywords:
                    self._embed[tok_idx] += 2.6 * self.concept_basis[:, concept_id]

        self._layer_weights = [
            (rng.normal(0.0, 0.05, size=(d_model, d_model))).astype(np.float32)
            for _ in range(n_layers)
        ]

        self._unembed = (rng.normal(0.0, 0.25, size=(d_model, self._vocab_size))).astype(
            np.float32
        )
        concept_targets = {
            0: ("paris", "france"),
            1: ("tokyo", "japan"),
            2: ("bad", "terrible"),
            3: ("great", "good"),
            4: ("terrible", "bad"),
            5: ("paris", "tokyo"),
            6: ("cortex", "neuron"),
            7: ("vector", "matrix"),
        }
        for cid, targets in concept_targets.items():
            for t_word in targets:
                if t_word in self._tok2id:
                    self._unembed[:, self._tok2id[t_word]] += 3.2 * self.concept_basis[:, cid]

    def decode_token(self, token_id: int) -> str:
        if 0 <= token_id < self._vocab_size:
            return self._vocab[token_id]
        return f"<tok_{token_id}>"

    def encode_single_token(self, text: str) -> int:
        clean = text.strip().strip(".,!?;:\"'()").lower()
        if not clean:
            raise ValueError("Token text cannot be empty.")
        if clean in self._tok2id:
            return self._tok2id[clean]
        raise ValueError(
            f"Token {text!r} not in mock vocabulary. Available: {self._vocab[1:]}"
        )

    def project_to_logits(self, residual: np.ndarray) -> np.ndarray:
        res_f = np.asarray(residual, dtype=np.float32)
        return (res_f @ self._unembed).astype(np.float32)

    def _tokenize(self, prompt: str) -> tuple[list[int], list[str]]:
        raw_words = _TOKEN_SPLIT_RE.findall(prompt)
        ids = [0]
        strs = ["<bos>"]
        for word in raw_words:
            clean = word.strip(".,!?;:\"'()")
            low = clean.lower()
            if low in self._tok2id:
                ids.append(self._tok2id[low])
                strs.append(word)
            else:
                digest = int(hashlib.sha256(low.encode("utf-8")).hexdigest()[:8], 16)
                ids.append(1 + (digest % (self._vocab_size - 1)))
                strs.append(word)
        return ids, strs

    def forward_with_cache(
        self,
        prompt: str,
        layers: list[int],
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> ForwardOutput:
        _ = site
        token_ids, token_strs = self._tokenize(prompt)
        h = self._embed[token_ids].copy()  # [seq_len, d_model]
        wanted = set(layers)
        cached: dict[int, np.ndarray] = {}

        for layer_idx in range(self.n_layers):
            prefix_ctx = np.cumsum(h, axis=0) / np.arange(1, h.shape[0] + 1)[:, None]
            delta = np.tanh(prefix_ctx @ self._layer_weights[layer_idx]) * 0.25
            if layer_idx == self.n_layers // 2:
                delta = delta + 0.35 * prefix_ctx
            h = (h + delta).astype(np.float32)

            if hook_fn is not None and layer_idx in wanted:
                h = np.asarray(hook_fn(layer_idx, h.copy()), dtype=np.float32)
            if layer_idx in wanted:
                cached[layer_idx] = h.copy()

        logits = self.project_to_logits(h)
        ce = compute_next_token_ce(logits, token_ids)
        return ForwardOutput(
            token_ids=token_ids,
            token_strs=token_strs,
            logits=logits,
            activations=cached,
            ce_loss=ce,
        )

    def generate_with_hook(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        layers: list[int] | None = None,
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> str:
        if max_new_tokens <= 0:
            return ""
        cur_prompt = prompt
        generated: list[str] = []
        hook_layers = layers or []
        for _ in range(max_new_tokens):
            fwd = self.forward_with_cache(
                prompt=cur_prompt,
                layers=hook_layers,
                site=site,
                hook_fn=hook_fn,
            )
            next_id = int(np.argmax(fwd.logits[-1]))
            tok = self.decode_token(next_id)
            generated.append(tok)
            cur_prompt = f"{cur_prompt} {tok}"
        return " ".join(generated)

    def build_mock_sae(
        self,
        layer: int = 3,
        d_sae: int = 128,
        threshold: float = 0.25,
        seed: int = 0,
    ) -> JumpReLUSAE:
        """Build a faithful mock JumpReLU SAE aligned to this subject's concept basis."""
        rng = np.random.default_rng(seed + layer)
        d = self.d_model
        w_enc = np.zeros((d, d_sae), dtype=np.float32)
        w_dec = np.zeros((d_sae, d), dtype=np.float32)

        w_enc[:, :d] = self.concept_basis
        w_dec[:d, :] = self.concept_basis.T

        if d_sae >= 2 * d:
            w_enc[:, d : 2 * d] = -self.concept_basis
            w_dec[d : 2 * d, :] = -self.concept_basis.T
            extra_start = 2 * d
        else:
            extra_start = d

        if d_sae > extra_start:
            rand_dirs = rng.normal(0.0, 1.0, size=(d, d_sae - extra_start)).astype(np.float32)
            rand_dirs /= np.maximum(np.linalg.norm(rand_dirs, axis=0, keepdims=True), 1e-8)
            w_enc[:, extra_start:] = rand_dirs * 0.4
            w_dec[extra_start:, :] = rand_dirs.T * 0.4

        b_enc = np.zeros(d_sae, dtype=np.float32)
        b_dec = np.zeros(d, dtype=np.float32)
        thresholds = np.full(d_sae, threshold, dtype=np.float32)
        thresholds[: len(MOCK_CONCEPTS)] = threshold * 0.6

        labels = {cid: name for cid, (name, _kw) in MOCK_CONCEPTS.items()}
        spec = SAECheckpointSpec(
            sae_id=f"mock_layer_{layer}_width_{d_sae}_l0_small",
            repo_id="mock/gemma-scope-2-micro",
            site=HookSite.RESID_POST,
            layer=layer,
            width_tag=str(d_sae),
            l0_tag="small",
            d_model=d,
            d_sae=d_sae,
            sha256="mock-deterministic-sae",
        )
        return JumpReLUSAE(
            w_enc=w_enc,
            b_enc=b_enc,
            w_dec=w_dec,
            b_dec=b_dec,
            threshold=thresholds,
            spec=spec,
            feature_labels=labels,
        )


def _resolve_attr_chain(model: Any, chains: tuple[tuple[str, ...], ...], label: str) -> Any:
    for path in chains:
        curr = model
        found = True
        for attr in path:
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                found = False
                break
        if found:
            return curr
    raise AttributeError(f"Could not locate {label} on {type(model).__name__}.")


def _resolve_transformer_layers(model: Any) -> Any:
    return _resolve_attr_chain(
        model,
        (
            ("model", "layers"),
            ("language_model", "model", "layers"),
            ("model", "language_model", "layers"),
        ),
        "transformer decoder layers",
    )


def _resolve_final_norm(model: Any) -> Any:
    return _resolve_attr_chain(
        model,
        (
            ("model", "norm"),
            ("language_model", "model", "norm"),
            ("model", "language_model", "norm"),
        ),
        "final RMSNorm",
    )


def _resolve_hidden_size(model: Any) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Could not determine hidden_size from model config.")


class HFGemmaSubject(SubjectBackend):
    """Local PyTorch forward-hook wrapper around Hugging Face Gemma 3 models."""

    def __init__(
        self,
        model_source: str | Path,
        device: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                'PyTorch and transformers are required for real Gemma models. '
                'Install with: pip install "tabir[torch]"'
            ) from exc

        self._torch = torch
        self.model_id = str(model_source)

        if device == "auto":
            if torch.backends.mps.is_available():
                resolved = "mps"
            elif torch.cuda.is_available():
                resolved = "cuda"
            else:
                resolved = "cpu"
        else:
            resolved = device
        self.device = resolved

        dtype = torch.bfloat16 if resolved in ("mps", "cuda") else torch.float32
        self._dtype = dtype
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=local_files_only,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            local_files_only=local_files_only,
            dtype=dtype,
        ).to(self.device)
        self._model.eval()

        self._layers = _resolve_transformer_layers(self._model)
        self._final_norm = _resolve_final_norm(self._model)
        self._lm_head = self._model.get_output_embeddings()
        self.n_layers = len(self._layers)
        self.d_model = _resolve_hidden_size(self._model)

        text_cfg = getattr(self._model.config, "text_config", self._model.config)
        self._final_softcap = getattr(text_cfg, "final_logit_softcapping", None)

    def decode_token(self, token_id: int) -> str:
        return str(self._tokenizer.decode([token_id]))

    def encode_single_token(self, text: str) -> int:
        if not text:
            raise ValueError("Token text cannot be empty.")
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Tokenizer produced no tokens for {text!r}.")
        return int(ids[0])

    def project_to_logits(self, residual: np.ndarray) -> np.ndarray:
        torch = self._torch
        arr = np.asarray(residual, dtype=np.float32)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        with torch.no_grad():
            t = torch.from_numpy(arr).to(device=self.device, dtype=self._dtype)
            normed = self._final_norm(t)
            logits = self._lm_head(normed)
            if self._final_softcap is not None and self._final_softcap > 0:
                cap = float(self._final_softcap)
                logits = torch.tanh(logits / cap) * cap
            out = logits.detach().float().cpu().numpy()
        return out[0] if was_1d else out

    def _module_for_site(self, layer_idx: int, site: HookSite) -> Any:
        block = self._layers[layer_idx]
        if site == HookSite.RESID_POST:
            return block
        if site == HookSite.ATTN_OUT:
            return block.self_attn
        if site == HookSite.MLP_OUT:
            return block.mlp
        raise ValueError(f"Unsupported hook site: {site}")

    def _register_hooks(
        self,
        layers: list[int],
        site: HookSite,
        hook_fn: ActivationHookFn | None,
        cached: dict[int, np.ndarray] | None,
    ) -> list[Any]:
        torch = self._torch
        handles: list[Any] = []

        def _make_hook(layer_idx: int) -> Any:
            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                is_tuple = isinstance(output, tuple)
                tensor = output[0] if is_tuple else output
                act_np = tensor[0].detach().float().cpu().numpy()

                if hook_fn is not None:
                    mod_np = np.asarray(hook_fn(layer_idx, act_np), dtype=np.float32)
                    if cached is not None:
                        cached[layer_idx] = mod_np.copy()
                    mod_t = torch.from_numpy(mod_np).unsqueeze(0).to(
                        device=tensor.device, dtype=tensor.dtype
                    )
                    return (mod_t, *output[1:]) if is_tuple else mod_t

                if cached is not None:
                    cached[layer_idx] = act_np
                return output

            return _hook

        for layer_idx in sorted(set(layers)):
            if not (0 <= layer_idx < self.n_layers):
                raise ValueError(
                    f"Requested layer {layer_idx} out of bounds for {self.n_layers} layers."
                )
            mod = self._module_for_site(layer_idx, site)
            handles.append(mod.register_forward_hook(_make_hook(layer_idx)))
        return handles

    def forward_with_cache(
        self,
        prompt: str,
        layers: list[int],
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> ForwardOutput:
        torch = self._torch
        enc = self._tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        token_ids = [int(i) for i in input_ids[0].tolist()]
        token_strs = [self.decode_token(tid) for tid in token_ids]

        cached: dict[int, np.ndarray] = {}
        handles = self._register_hooks(layers, site, hook_fn, cached)
        try:
            with torch.no_grad():
                out = self._model(input_ids=input_ids, use_cache=False)
                logits_np = out.logits[0].detach().float().cpu().numpy()
        finally:
            for h in handles:
                h.remove()

        ce = compute_next_token_ce(logits_np, token_ids)
        return ForwardOutput(
            token_ids=token_ids,
            token_strs=token_strs,
            logits=logits_np,
            activations=cached,
            ce_loss=ce,
        )

    def generate_with_hook(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        layers: list[int] | None = None,
        site: HookSite = HookSite.RESID_POST,
        hook_fn: ActivationHookFn | None = None,
    ) -> str:
        if max_new_tokens <= 0:
            return ""
        torch = self._torch
        enc = self._tokenizer(prompt, return_tensors="pt")
        cur_ids = enc["input_ids"].to(self.device)

        eos_ids: set[int] = set()
        for raw_eos in (
            self._tokenizer.eos_token_id,
            getattr(self._model.config, "eos_token_id", None),
        ):
            if isinstance(raw_eos, int):
                eos_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple)):
                eos_ids.update(int(x) for x in raw_eos)

        generated: list[int] = []
        handles = self._register_hooks(layers or [], site, hook_fn, cached=None)
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    out = self._model(input_ids=cur_ids, use_cache=False)
                    next_id = int(torch.argmax(out.logits[0, -1]).item())
                    if next_id in eos_ids:
                        break
                    generated.append(next_id)
                    next_t = torch.tensor([[next_id]], device=self.device, dtype=cur_ids.dtype)
                    cur_ids = torch.cat([cur_ids, next_t], dim=1)
        finally:
            for h in handles:
                h.remove()

        return str(self._tokenizer.decode(generated, skip_special_tokens=True))