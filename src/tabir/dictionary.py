from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import daftar

from tabir.embeddings import EmbeddingBackend
from tabir.schema import FeatureRecord, FeatureSearchHit, HookSite

TABLE_NAME = "feature_dictionary"
_SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _escape_sql(val: str) -> str:
    return val.replace("'", "''")


def _labels_path(workspace_dir: Path, sae_id: str) -> Path:
    safe = _SAFE_FILE_RE.sub("_", sae_id)
    return workspace_dir / "dictionary" / f"{safe}_labels.json"


def load_cached_labels(workspace_dir: Path, sae_id: str) -> dict[int, str]:
    """Load saved feature labels for an SAE without requiring LanceDB."""
    path = _labels_path(workspace_dir, sae_id)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {int(k): str(v) for k, v in raw.items()}


def save_cached_labels(workspace_dir: Path, sae_id: str, labels: dict[int, str]) -> Path:
    """Merge and persist human-readable feature labels for an SAE."""
    path = _labels_path(workspace_dir, sae_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = load_cached_labels(workspace_dir, sae_id)
    merged.update(labels)
    path.write_text(
        json.dumps({str(k): v for k, v in sorted(merged.items())}, indent=2),
        encoding="utf-8",
    )
    return path


class FeatureDictionaryStore:
    """Local LanceDB semantic index over SAE feature descriptions and activation contexts."""

    def __init__(self, workspace_dir: Path, dim: int = 256) -> None:
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                'LanceDB is required for semantic feature indexing/search. '
                'Install with: pip install "tabir[search]"'
            ) from exc

        self.workspace_dir = workspace_dir
        self.dim = dim
        self.db_dir = workspace_dir / "lancedb"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.db_dir))

    def _arrow_schema(self) -> Any:
        import pyarrow as pa

        return pa.schema(
            [
                pa.field("record_id", pa.string()),
                pa.field("sae_id", pa.string()),
                pa.field("feature_id", pa.int32()),
                pa.field("layer", pa.int32()),
                pa.field("site", pa.string()),
                pa.field("label", pa.string()),
                pa.field("description", pa.string()),
                pa.field("confidence", pa.string()),
                pa.field("source", pa.string()),
                pa.field("max_activation", pa.float32()),
                pa.field("top_tokens_json", pa.string()),
                pa.field("search_text", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.dim)),
            ]
        )

    def _get_table(self) -> Any | None:
        try:
            return self._db.open_table(TABLE_NAME)
        except (ValueError, FileNotFoundError, KeyError, RuntimeError):
            return None

    def count_rows(self) -> int:
        tbl = self._get_table()
        return int(tbl.count_rows()) if tbl is not None else 0

    def upsert_records(
        self,
        records: list[FeatureRecord],
        embedder: EmbeddingBackend,
    ) -> tuple[int, str | None]:
        """Idempotently embed and upsert feature records into LanceDB + label cache."""
        if not records:
            return 0, None
        if embedder.dim != self.dim:
            raise ValueError(
                f"Embedder dim ({embedder.dim}) does not match store dim ({self.dim})."
            )

        params = {
            "n_records": len(records),
            "embed_model": embedder.model_id,
            "dim": self.dim,
            "sae_ids": sorted({r.sae_id for r in records}),
        }

        with daftar.track("tabir.dictionary.upsert", params=params, seed=0) as run:
            texts = [r.to_search_text() for r in records]
            vecs = embedder.embed_documents(texts)

            rows: list[dict[str, Any]] = []
            labels_by_sae: dict[str, dict[int, str]] = {}
            record_ids: list[str] = []

            for rec, text, vec in zip(records, texts, vecs, strict=True):
                rid = f"{rec.sae_id}:{rec.feature_id}"
                record_ids.append(rid)
                rows.append(
                    {
                        "record_id": rid,
                        "sae_id": rec.sae_id,
                        "feature_id": int(rec.feature_id),
                        "layer": int(rec.layer),
                        "site": rec.site.value,
                        "label": rec.label,
                        "description": rec.description,
                        "confidence": rec.confidence,
                        "source": rec.source,
                        "max_activation": float(rec.max_activation),
                        "top_tokens_json": json.dumps(rec.top_tokens),
                        "search_text": text,
                        "vector": vec.tolist(),
                    }
                )
                if rec.label and rec.confidence != "unlabeled":
                    labels_by_sae.setdefault(rec.sae_id, {})[rec.feature_id] = rec.label

            tbl = self._get_table()
            if tbl is None:
                self._db.create_table(TABLE_NAME, data=rows, schema=self._arrow_schema())
            else:
                in_clause = ", ".join(f"'{_escape_sql(rid)}'" for rid in record_ids)
                tbl.delete(f"record_id IN ({in_clause})")
                tbl.add(rows)

            for sae_id, mapping in labels_by_sae.items():
                save_cached_labels(self.workspace_dir, sae_id, mapping)

            run.log_result("rows_upserted", len(rows))
            run.log_result("total_dictionary_rows", self.count_rows())
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        return len(rows), str(run_id) if run_id else None

    def _rows_to_hits(self, raw_rows: list[dict[str, Any]]) -> list[FeatureSearchHit]:
        hits: list[FeatureSearchHit] = []
        for row in raw_rows:
            dist = float(row.get("_distance", 0.0))
            score = round(1.0 - dist, 4)
            try:
                top_tokens = json.loads(row.get("top_tokens_json", "[]"))
            except json.JSONDecodeError:
                top_tokens = []
            hits.append(
                FeatureSearchHit(
                    feature_id=int(row["feature_id"]),
                    sae_id=str(row["sae_id"]),
                    layer=int(row["layer"]),
                    site=HookSite(str(row["site"])),
                    label=str(row["label"]),
                    description=str(row["description"]),
                    confidence=str(row["confidence"]),
                    source=str(row["source"]),
                    max_activation=round(float(row["max_activation"]), 4),
                    top_tokens=[str(t) for t in top_tokens],
                    score=score,
                )
            )
        return hits

    def search_text(
        self,
        query: str,
        embedder: EmbeddingBackend,
        limit: int = 8,
        sae_id: str | None = None,
        layer: int | None = None,
    ) -> list[FeatureSearchHit]:
        """Search indexed SAE features by natural-language concept."""
        tbl = self._get_table()
        if tbl is None or tbl.count_rows() == 0:
            return []

        q_vec = embedder.embed_query(query)
        search = tbl.search(q_vec.tolist()).metric("cosine")

        clauses: list[str] = []
        if sae_id is not None:
            clauses.append(f"sae_id = '{_escape_sql(sae_id)}'")
        if layer is not None:
            clauses.append(f"layer = {int(layer)}")
        if clauses:
            search = search.where(" AND ".join(clauses), prefilter=True)

        raw = search.limit(limit).to_list()
        return self._rows_to_hits(raw)

    def search_similar_feature(
        self,
        sae_id: str,
        feature_id: int,
        limit: int = 8,
    ) -> list[FeatureSearchHit]:
        """Find other indexed features semantically closest to a given feature_id."""
        tbl = self._get_table()
        if tbl is None or tbl.count_rows() == 0:
            return []

        rid = f"{sae_id}:{int(feature_id)}"
        matches = tbl.search().where(f"record_id = '{_escape_sql(rid)}'").limit(1).to_list()
        if not matches:
            raise KeyError(f"Feature {rid} is not indexed in the feature dictionary.")

        ref_vec = matches[0]["vector"]
        raw = (
            tbl.search(ref_vec)
            .metric("cosine")
            .where(f"record_id != '{_escape_sql(rid)}'", prefilter=True)
            .limit(limit)
            .to_list()
        )
        return self._rows_to_hits(raw)