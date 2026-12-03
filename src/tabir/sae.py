from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tabir.schema import HookSite, SAECheckpointSpec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_key(mapping: dict[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray:
    for key in candidates:
        if key in mapping:
            return np.asarray(mapping[key], dtype=np.float32)
    raise KeyError(f"None of keys {candidates} found in SAE weights (got {sorted(mapping.keys())})")


class JumpReLUSAE:
    """Native JumpReLU Sparse Autoencoder compatible with Gemma Scope 2 checkpoints.

    Forward equations:
        pre = x @ w_enc + b_enc
        acts = relu(pre) * (pre > threshold)
        x_hat = acts @ w_dec + b_dec
    """

    def __init__(
        self,
        w_enc: np.ndarray,
        b_enc: np.ndarray,
        w_dec: np.ndarray,
        b_dec: np.ndarray,
        threshold: np.ndarray,
        spec: SAECheckpointSpec,
        feature_labels: dict[int, str] | None = None,
    ) -> None:
        self.w_enc = np.asarray(w_enc, dtype=np.float32)
        self.b_enc = np.asarray(b_enc, dtype=np.float32)
        self.w_dec = np.asarray(w_dec, dtype=np.float32)
        self.b_dec = np.asarray(b_dec, dtype=np.float32)
        self.threshold = np.asarray(threshold, dtype=np.float32)
        self.spec = spec
        self.feature_labels: dict[int, str] = feature_labels or {}

        d_model, d_sae = self.w_enc.shape
        if self.w_dec.shape != (d_sae, d_model):
            raise ValueError(
                f"Shape mismatch: w_enc={self.w_enc.shape}, expected w_dec={(d_sae, d_model)}, "
                f"got {self.w_dec.shape}"
            )
        if self.b_enc.shape != (d_sae,) or self.threshold.shape != (d_sae,):
            raise ValueError("b_enc and threshold must both have shape (d_sae,)")
        if self.b_dec.shape != (d_model,):
            raise ValueError("b_dec must have shape (d_model,)")

        self._dec_norms = np.linalg.norm(self.w_dec, axis=-1)

    @property
    def d_model(self) -> int:
        return int(self.w_enc.shape[0])

    @property
    def d_sae(self) -> int:
        return int(self.w_enc.shape[1])

    def decoder_norm(self, feature_id: int) -> float:
        return float(self._dec_norms[feature_id])

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Project dense activations [..., d_model] into sparse latents [..., d_sae]."""
        x_f = np.asarray(x, dtype=np.float32)
        pre = x_f @ self.w_enc + self.b_enc
        return np.where(pre > self.threshold, np.maximum(pre, 0.0), 0.0).astype(np.float32)

    def decode(self, acts: np.ndarray) -> np.ndarray:
        """Reconstruct dense activations [..., d_model] from sparse latents [..., d_sae]."""
        a_f = np.asarray(acts, dtype=np.float32)
        return (a_f @ self.w_dec + self.b_dec).astype(np.float32)

    def reconstruct(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (sparse_acts, x_hat) for input activations x."""
        acts = self.encode(x)
        return acts, self.decode(acts)

    def splice(self, x: np.ndarray, modified_acts: np.ndarray) -> np.ndarray:
        """Error-preserving intervention splice: decode(modified) + (x - decode(original)).

        Guarantees zero reconstruction distortion when modified_acts equals encode(x).
        """
        x_f = np.asarray(x, dtype=np.float32)
        orig_acts = self.encode(x_f)
        orig_hat = self.decode(orig_acts)
        error_residual = x_f - orig_hat
        return (self.decode(modified_acts) + error_residual).astype(np.float32)

    def save_npz(self, out_dir: Path) -> Path:
        """Save SAE weights (.npz) and spec metadata (config.json) locally."""
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "params.npz"
        np.savez(
            weights_path,
            w_enc=self.w_enc,
            b_enc=self.b_enc,
            w_dec=self.w_dec,
            b_dec=self.b_dec,
            threshold=self.threshold,
        )
        updated_spec = self.spec.model_copy(
            update={
                "sha256": sha256_file(weights_path),
                "local_path": str(weights_path),
            }
        )
        self.spec = updated_spec
        meta_path = out_dir / "tabir_sae_spec.json"
        meta_path.write_text(
            json.dumps(
                {
                    "spec": updated_spec.model_dump(mode="json"),
                    "feature_labels": {str(k): v for k, v in self.feature_labels.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return weights_path

    @classmethod
    def from_path(
        cls,
        path: Path,
        *,
        layer: int | None = None,
        site: HookSite = HookSite.RESID_POST,
        repo_id: str = "local",
    ) -> JumpReLUSAE:
        """Load a Gemma Scope 2 (.safetensors) or local (.npz) JumpReLU SAE checkpoint."""
        target = path
        if target.is_dir():
            for candidate in ("params.safetensors", "params.npz"):
                if (target / candidate).exists():
                    target = target / candidate
                    break

        if not target.exists():
            raise FileNotFoundError(f"SAE checkpoint not found: {path}")

        if target.suffix == ".safetensors":
            try:
                from safetensors.numpy import load_file
            except ImportError as exc:
                raise ImportError(
                    'safetensors is required to load Gemma Scope 2 checkpoints. '
                    'Install with: pip install "tabir[torch]"'
                ) from exc
            raw = dict(load_file(str(target)))
        elif target.suffix == ".npz":
            with np.load(target) as data:
                raw = {k: data[k] for k in data.files}
        else:
            raise ValueError(f"Unsupported SAE file format: {target.suffix}")

        w_enc = _pick_key(raw, ("w_enc", "W_enc"))
        b_enc = _pick_key(raw, ("b_enc",))
        w_dec = _pick_key(raw, ("w_dec", "W_dec"))
        b_dec = _pick_key(raw, ("b_dec",))
        threshold = _pick_key(raw, ("threshold", "thresholds"))

        d_model, d_sae = int(w_enc.shape[0]), int(w_enc.shape[1])
        file_hash = sha256_file(target)

        # Load sidecar metadata if saved by tabir or Gemma Scope 2 config.json
        feature_labels: dict[int, str] = {}
        spec: SAECheckpointSpec | None = None
        spec_json = target.parent / "tabir_sae_spec.json"
        if spec_json.exists():
            parsed = json.loads(spec_json.read_text(encoding="utf-8"))
            spec = SAECheckpointSpec.model_validate(parsed["spec"]).model_copy(
                update={"sha256": file_hash, "local_path": str(target)}
            )
            feature_labels = {
                int(k): str(v) for k, v in parsed.get("feature_labels", {}).items()
            }

        if spec is None:
            inferred_layer = layer if layer is not None else _infer_layer_from_path(target)
            cfg_json = target.parent / "config.json"
            cfg_meta: dict[str, Any] = {}
            if cfg_json.exists():
                try:
                    cfg_meta = json.loads(cfg_json.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    cfg_meta = {}

            width_tag = _infer_width_tag(d_sae)
            l0_tag = str(cfg_meta.get("l0_tag") or _infer_l0_tag(target))
            sae_id = target.parent.name if target.parent.name else target.stem
            spec = SAECheckpointSpec(
                sae_id=sae_id,
                repo_id=str(cfg_meta.get("repo_id", repo_id)),
                site=site,
                layer=inferred_layer,
                width_tag=width_tag,
                l0_tag=l0_tag,
                d_model=d_model,
                d_sae=d_sae,
                sha256=file_hash,
                local_path=str(target),
            )

        return cls(
            w_enc=w_enc,
            b_enc=b_enc,
            w_dec=w_dec,
            b_dec=b_dec,
            threshold=threshold,
            spec=spec,
            feature_labels=feature_labels,
        )


def _infer_layer_from_path(path: Path) -> int:
    for part in path.parts:
        if "layer_" in part:
            after = part.split("layer_", maxsplit=1)[1]
            digits = ""
            for ch in after:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                return int(digits)
    return 0


def _infer_width_tag(d_sae: int) -> str:
    if d_sae >= 1_000_000:
        return "1m"
    if d_sae >= 1024:
        return f"{round(d_sae / 1024)}k"
    return str(d_sae)


def _infer_l0_tag(path: Path) -> str:
    joined = str(path).lower()
    for tag in ("small", "medium", "big", "large"):
        if f"l0_{tag}" in joined:
            return tag
    return "unknown"


def compute_reconstruction_metrics(
    x: np.ndarray,
    x_hat: np.ndarray,
    acts: np.ndarray,
) -> dict[str, float]:
    """Compute L0 sparsity, explained variance R^2, and mean cosine similarity."""
    x_2d = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    xh_2d = np.asarray(x_hat, dtype=np.float64).reshape(-1, x_hat.shape[-1])
    a_2d = np.asarray(acts, dtype=np.float64).reshape(-1, acts.shape[-1])

    l0_per_tok = np.sum(a_2d > 0.0, axis=-1)
    mean_l0 = float(np.mean(l0_per_tok)) if l0_per_tok.size > 0 else 0.0

    residual_var = float(np.sum((x_2d - xh_2d) ** 2))
    total_var = float(np.sum((x_2d - np.mean(x_2d, axis=0, keepdims=True)) ** 2))
    if total_var <= 1e-12:
        r2 = 1.0 if residual_var <= 1e-12 else 0.0
    else:
        r2 = 1.0 - (residual_var / total_var)

    x_norm = np.linalg.norm(x_2d, axis=-1)
    xh_norm = np.linalg.norm(xh_2d, axis=-1)
    denom = np.maximum(x_norm * xh_norm, 1e-12)
    cos = float(np.mean(np.sum(x_2d * xh_2d, axis=-1) / denom))

    return {
        "mean_l0": round(mean_l0, 3),
        "explained_variance_r2": round(r2, 5),
        "mean_cosine_similarity": round(cos, 5),
    }