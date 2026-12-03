from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Literal

import daftar
import numpy as np
from pydantic import BaseModel, Field

from tabir.dictionary import FeatureDictionaryStore
from tabir.embeddings import EmbeddingBackend
from tabir.sae import JumpReLUSAE
from tabir.schema import AutoInterpReport, FeatureExample, FeatureRecord
from tabir.subject import SubjectBackend

DEFAULT_CORPUS_PROMPTS: tuple[str, ...] = (
    "The Eiffel Tower is located in the capital of France, Paris.",
    "The Louvre Museum sits beside the Seine river in Paris, France.",
    "Tokyo is the capital city of Japan near Mount Fuji and Kyoto.",
    "Osaka and Tokyo are major metropolitan cities in Japan.",
    "The movie was not good and the ending was terrible.",
    "I would never recommend this awful film without warning.",
    "The concert was great and we had a wonderful evening.",
    "This excellent book is a truly great achievement.",
    "Each cortical neuron integrates synaptic inputs inside the brain.",
    "Biophysical modeling of cortex and synapse dynamics explains EEG waves.",
    "The eigenvalues of a symmetric matrix span an orthonormal vector basis.",
    "Compute the integral and vector sum to prove the theorem.",
    "Tehran is the capital city of Iran located beneath the Alborz mountains.",
    "Istanbul bridges Europe and Asia across the Bosphorus strait.",
    "Sparse autoencoders decompose polysemantic activations into monosemantic latents.",
    "Causal ablation tests whether a neural feature is necessary for prediction.",
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


class _ExplanationPayload(BaseModel):
    label: str = Field(..., min_length=2, max_length=64)
    description: str = Field(..., min_length=5, max_length=280)
    confidence: Literal["high", "medium", "low"] = "medium"


class AutoInterpBackend(ABC):
    """Interface for local feature explanation models."""

    model_id: str

    @abstractmethod
    def explain_feature(
        self,
        feature_id: int,
        top_examples: list[FeatureExample],
        top_tokens: list[str],
        top_promoted_tokens: list[str],
        existing_label: str | None = None,
    ) -> tuple[str, str, Literal["high", "medium", "low"]]:
        """Return (short_label, description, confidence) for one SAE feature."""


class DeterministicMockExplainer(AutoInterpBackend):
    """Offline rule-based feature explainer for fast unit tests and smoke runs."""

    def __init__(self) -> None:
        self.model_id = "mock-autointerp-explainer"

    def explain_feature(
        self,
        feature_id: int,
        top_examples: list[FeatureExample],
        top_tokens: list[str],
        top_promoted_tokens: list[str],
        existing_label: str | None = None,
    ) -> tuple[str, str, Literal["high", "medium", "low"]]:
        clean_toks = [t.strip() for t in top_tokens if t.strip()][:4]
        clean_promo = [t.strip() for t in top_promoted_tokens if t.strip()][:4]

        if existing_label:
            label = existing_label
            conf: Literal["high", "medium", "low"] = "high"
        elif clean_toks:
            slug = "_".join(re.sub(r"[^a-z0-9]+", "", t.lower()) for t in clean_toks[:2])
            label = slug.strip("_") or f"latent_{feature_id}"
            conf = "medium"
        else:
            label = f"latent_{feature_id}"
            conf = "low"

        tok_part = ", ".join(repr(t) for t in clean_toks) or "none"
        promo_part = ", ".join(repr(t) for t in clean_promo) or "none"
        desc = (
            f"Fires on tokens {tok_part} across {len(top_examples)} local contexts; "
            f"decoder direction promotes {promo_part}."
        )
        return label, desc, conf


class OllamaExplainer(AutoInterpBackend):
    """Local Ollama structured-JSON explainer (e.g., gemma3:4b, gemma4:e2b)."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        host: str = "http://127.0.0.1:11434",
    ) -> None:
        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                'ollama client is required for local LLM auto-interp. '
                'Install with: pip install "tabir[ollama]"'
            ) from exc

        self.model_id = f"ollama/{model}"
        self._model = model
        self._client = ollama.Client(host=host)

    def explain_feature(
        self,
        feature_id: int,
        top_examples: list[FeatureExample],
        top_tokens: list[str],
        top_promoted_tokens: list[str],
        existing_label: str | None = None,
    ) -> tuple[str, str, Literal["high", "medium", "low"]]:
        ex_lines = "\n".join(
            f"- act={e.activation:.2f} | token={e.token_str!r} | {e.context_snippet}"
            for e in top_examples[:6]
        )
        prompt = (
            "You are a mechanistic interpretability researcher labeling one Sparse Autoencoder "
            f"(SAE) feature (#{feature_id}). Return JSON with keys: "
            "'label' (2-5 words snake_case or short phrase), "
            "'description' (1 concise sentence explaining when it activates and what it promotes), "
            "and 'confidence' ('high', 'medium', or 'low').\n\n"
            f"Top activating tokens: {top_tokens[:8]}\n"
            f"Top decoder-promoted vocabulary tokens: {top_promoted_tokens[:8]}\n"
            f"Top activating contexts (active token marked with << >>):\n{ex_lines}\n"
        )
        if existing_label:
            prompt += f"Prior hint label: {existing_label}\n"

        resp = self._client.chat(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            format=_ExplanationPayload.model_json_schema(),
            options={"temperature": 0.0},
        )
        raw_content = resp.message.content or ""
        try:
            parsed = _ExplanationPayload.model_validate_json(raw_content)
        except Exception:
            match = _JSON_OBJ_RE.search(raw_content)
            if not match:
                raise ValueError(
                    f"Ollama explainer returned non-JSON content: {raw_content[:200]}"
                ) from None
            parsed = _ExplanationPayload.model_validate(json.loads(match.group(0)))

        return parsed.label.strip(), parsed.description.strip(), parsed.confidence


def _build_snippet(token_strs: list[str], pos: int, radius: int = 4) -> str:
    lo = max(0, pos - radius)
    hi = min(len(token_strs), pos + radius + 1)
    parts: list[str] = []
    for idx in range(lo, hi):
        tok = token_strs[idx]
        if idx == pos:
            parts.append(f"<<{tok}>>")
        else:
            parts.append(tok)
    joined = " ".join(parts) if all(not t.startswith(" ") for t in parts) else "".join(parts)
    return joined.strip()


class AutoInterpEngine:
    """Collects max-activating contexts + decoder projections and explains SAE features."""

    def __init__(
        self,
        workspace_dir: Path,
        subject: SubjectBackend,
        explainer: AutoInterpBackend,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.subject = subject
        self.explainer = explainer

    def scan_corpus(
        self,
        sae: JumpReLUSAE,
        prompts: list[str] | None = None,
        feature_ids: list[int] | None = None,
        top_n_features: int = 12,
        examples_per_feature: int = 5,
    ) -> list[FeatureRecord]:
        """Scan prompts through subject + SAE and build corpus-grounded FeatureRecords."""
        corpus = prompts if prompts else list(DEFAULT_CORPUS_PROMPTS)
        layer = sae.spec.layer
        site = sae.spec.site

        # Collect per-token activations (skipping BOS at pos 0)
        act_rows: list[np.ndarray] = []
        meta_rows: list[tuple[str, int, list[str]]] = []

        for prompt in corpus:
            fwd = self.subject.forward_with_cache(
                prompt=prompt,
                layers=[layer],
                site=site,
            )
            acts = sae.encode(fwd.activations[layer])  # [seq_len, d_sae]
            start_pos = 1 if acts.shape[0] > 1 else 0
            for pos in range(start_pos, acts.shape[0]):
                act_rows.append(acts[pos])
                meta_rows.append((prompt, pos, fwd.token_strs))

        if not act_rows:
            return []

        mat = np.stack(act_rows, axis=0)  # [N_tokens, d_sae]
        max_acts = np.max(mat, axis=0)
        mean_acts = np.mean(mat, axis=0)
        freqs = np.mean(mat > 0.0, axis=0)

        if feature_ids is not None and len(feature_ids) > 0:
            selected_ids = [fid for fid in feature_ids if 0 <= fid < sae.d_sae]
        else:
            # Prefer features that fire selectively (active on <= 60% of tokens) with strong peak
            selective_score = max_acts * np.where(freqs <= 0.65, 1.0, 0.25)
            nz = np.flatnonzero(max_acts > 0.0)
            order = nz[np.argsort(selective_score[nz])[::-1]][:top_n_features]
            selected_ids = [int(i) for i in order]

        records: list[FeatureRecord] = []
        for fid in selected_ids:
            col = mat[:, fid]
            top_row_idx = np.argsort(col)[::-1][:examples_per_feature]
            examples: list[FeatureExample] = []
            tok_counter: Counter[str] = Counter()

            for ridx in top_row_idx:
                val = float(col[ridx])
                if val <= 0.0:
                    continue
                prompt_text, pos, tstrs = meta_rows[int(ridx)]
                tok_str = tstrs[pos]
                tok_counter[tok_str] += 1
                examples.append(
                    FeatureExample(
                        prompt=prompt_text,
                        position=pos,
                        token_str=tok_str,
                        activation=round(val, 4),
                        context_snippet=_build_snippet(tstrs, pos),
                    )
                )

            # Project decoder vector through final norm + unembedding to see promoted tokens
            scale = max(float(max_acts[fid]), 1.0)
            dec_logits = self.subject.project_to_logits(sae.w_dec[fid] * scale)
            promo_ids = np.argsort(dec_logits)[::-1][:8]
            promoted_tokens = [self.subject.decode_token(int(tid)) for tid in promo_ids]
            top_tokens = [tok for tok, _cnt in tok_counter.most_common(8)]

            existing = sae.feature_labels.get(fid)
            records.append(
                FeatureRecord(
                    feature_id=fid,
                    sae_id=sae.spec.sae_id,
                    layer=layer,
                    site=site,
                    label=existing or f"feature_{fid}",
                    description=(
                        f"Scanned latent #{fid} (max={float(max_acts[fid]):.2f}); "
                        f"top tokens: {', '.join(top_tokens[:5])}."
                    ),
                    confidence="high" if existing else "unlabeled",
                    max_activation=round(float(max_acts[fid]), 4),
                    mean_activation=round(float(mean_acts[fid]), 4),
                    activation_frequency=round(float(freqs[fid]), 4),
                    top_tokens=top_tokens,
                    top_promoted_tokens=promoted_tokens,
                    top_examples=examples,
                    source="sae_label" if existing else "corpus_scan",
                )
            )
        return records

    def explain_features(
        self,
        sae: JumpReLUSAE,
        prompts: list[str] | None = None,
        feature_ids: list[int] | None = None,
        top_n_features: int = 8,
        examples_per_feature: int = 5,
        store: FeatureDictionaryStore | None = None,
        embedder: EmbeddingBackend | None = None,
        save: bool = True,
    ) -> AutoInterpReport:
        """Scan corpus, generate local LLM explanations, log to daftar, and index into LanceDB."""
        corpus = prompts if prompts else list(DEFAULT_CORPUS_PROMPTS)
        digest = hashlib.sha256(
            f"{self.subject.model_id}|{sae.spec.sae_id}|{self.explainer.model_id}|"
            f"{feature_ids}|{top_n_features}|{len(corpus)}".encode()
        ).hexdigest()[:10]
        autointerp_id = f"autointerp-{digest}"

        params = {
            "autointerp_id": autointerp_id,
            "subject_model": self.subject.model_id,
            "sae_id": sae.spec.sae_id,
            "explainer_model": self.explainer.model_id,
            "n_prompts": len(corpus),
            "requested_features": feature_ids or [],
            "top_n_features": top_n_features,
        }

        with daftar.track("tabir.autointerp.run", params=params, seed=0) as run:
            scanned = self.scan_corpus(
                sae=sae,
                prompts=corpus,
                feature_ids=feature_ids,
                top_n_features=top_n_features,
                examples_per_feature=examples_per_feature,
            )

            explained: list[FeatureRecord] = []
            for rec in scanned:
                label, desc, conf = self.explainer.explain_feature(
                    feature_id=rec.feature_id,
                    top_examples=rec.top_examples,
                    top_tokens=rec.top_tokens,
                    top_promoted_tokens=rec.top_promoted_tokens,
                    existing_label=sae.feature_labels.get(rec.feature_id),
                )
                sae.feature_labels[rec.feature_id] = label
                explained.append(
                    rec.model_copy(
                        update={
                            "label": label,
                            "description": desc,
                            "confidence": conf,
                            "source": "autointerp",
                        }
                    )
                )

            run.log_result("n_features_explained", len(explained))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        run_id_str = str(run_id) if run_id else None
        final_records = [r.model_copy(update={"daftar_run_id": run_id_str}) for r in explained]

        if store is not None and embedder is not None and final_records:
            store.upsert_records(final_records, embedder=embedder)

        report = AutoInterpReport(
            autointerp_id=autointerp_id,
            subject_model=self.subject.model_id,
            sae_spec=sae.spec,
            explainer_model=self.explainer.model_id,
            n_prompts_scanned=len(corpus),
            n_features_explained=len(final_records),
            records=final_records,
            daftar_run_id=run_id_str,
        )
        if save:
            report.save(self.workspace_dir)
        return report