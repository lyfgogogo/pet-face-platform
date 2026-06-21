"""Gallery backends for JSON fallback and Milvus vector search."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from configs.config import (
    AUTO_NOTIFY_THRESHOLD,
    BODY_GALLERY_PATH,
    GALLERY_BACKEND,
    GALLERY_PATH,
    MANUAL_REVIEW_THRESHOLD,
    MILVUS_BODY_COLLECTION,
    MILVUS_COLLECTION,
    MILVUS_HOST,
    MILVUS_INDEX_TYPE,
    MILVUS_METRIC_TYPE,
    MILVUS_PORT,
    USE_JSON_GALLERY_FALLBACK,
)

try:
    from pymilvus import (  # type: ignore
        Collection,
        CollectionSchema,
        DataType,
        FieldSchema,
        connections,
        utility,
    )

    HAS_MILVUS = True
except Exception:  # pragma: no cover
    Collection = Any  # type: ignore
    CollectionSchema = Any  # type: ignore
    DataType = Any  # type: ignore
    FieldSchema = Any  # type: ignore
    connections = None  # type: ignore
    utility = None  # type: ignore
    HAS_MILVUS = False


def normalize_embedding(vector: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("Embedding norm is zero.")
    return arr / norm


def aggregate_embeddings(vectors: list[np.ndarray | list[float]]) -> np.ndarray:
    if not vectors:
        raise ValueError("At least one embedding is required.")
    stacked = np.stack([normalize_embedding(v) for v in vectors], axis=0)
    return normalize_embedding(stacked.mean(axis=0))


def classify_confidence(similarity: float) -> str:
    if similarity >= AUTO_NOTIFY_THRESHOLD:
        return "high"
    if similarity >= MANUAL_REVIEW_THRESHOLD:
        return "medium"
    return "low"


@dataclass
class GalleryRecord:
    pet_id: str
    embedding: list[float]
    species: str = "cat"
    created_at: int = 0
    metadata: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "pet_id": self.pet_id,
            "embedding": self.embedding,
            "species": self.species,
            "created_at": self.created_at,
            "metadata": self.metadata or {},
        }


class GalleryBackend(Protocol):
    def upsert(
        self,
        pet_id: str,
        embedding: np.ndarray | list[float],
        species: str = "cat",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        ...

    def search(
        self,
        embedding: np.ndarray | list[float],
        top_k: int = 5,
        species: str | None = "cat",
    ) -> list[dict[str, Any]]:
        ...

    def count(self) -> int:
        ...


class JsonGalleryBackend:
    def __init__(self, path: str | Path = GALLERY_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, GalleryRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return

        if isinstance(raw, dict) and "records" in raw:
            iterable = raw["records"]
        elif isinstance(raw, dict) and "labels" in raw and "feats" in raw:
            iterable = [
                {
                    "pet_id": label,
                    "embedding": feat,
                    "species": "cat",
                    "created_at": int(time.time()),
                    "metadata": {},
                }
                for label, feat in zip(raw["labels"], raw["feats"])
            ]
        elif isinstance(raw, list):
            iterable = raw
        else:
            iterable = []

        for item in iterable:
            pet_id = item.get("pet_id") or item.get("label")
            embedding = item.get("embedding")
            if pet_id and embedding:
                self.records[pet_id] = GalleryRecord(
                    pet_id=pet_id,
                    embedding=normalize_embedding(embedding).tolist(),
                    species=item.get("species", "cat"),
                    created_at=int(item.get("created_at", int(time.time()))),
                    metadata=item.get("metadata") or {},
                )

    def _flush(self) -> None:
        payload = {
            "backend": "json",
            "record_count": len(self.records),
            "records": [record.as_dict() for record in self.records.values()],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def upsert(
        self,
        pet_id: str,
        embedding: np.ndarray | list[float],
        species: str = "cat",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.records[pet_id] = GalleryRecord(
            pet_id=pet_id,
            embedding=normalize_embedding(embedding).tolist(),
            species=species,
            created_at=int(time.time()),
            metadata=metadata or {},
        )
        self._flush()

    def search(
        self,
        embedding: np.ndarray | list[float],
        top_k: int = 5,
        species: str | None = "cat",
    ) -> list[dict[str, Any]]:
        if not self.records:
            return []
        query = normalize_embedding(embedding)
        candidates: list[dict[str, Any]] = []
        for record in self.records.values():
            if species and record.species != species:
                continue
            score = float(np.dot(query, np.asarray(record.embedding, dtype=np.float32)))
            candidates.append(
                {
                    "pet_id": record.pet_id,
                    "species": record.species,
                    "similarity": round(score, 4),
                    "confidence": classify_confidence(score),
                    "metadata": record.metadata or {},
                }
            )
        candidates.sort(key=lambda item: item["similarity"], reverse=True)
        return candidates[:top_k]

    def count(self) -> int:
        return len(self.records)


class MilvusGalleryBackend:
    def __init__(
        self,
        host: str = MILVUS_HOST,
        port: str = MILVUS_PORT,
        collection_name: str = MILVUS_COLLECTION,
    ) -> None:
        if not HAS_MILVUS:
            raise RuntimeError("pymilvus is not installed.")
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.collection = self._ensure_collection()

    def _ensure_collection(self) -> Collection:
        connections.connect(alias="default", host=self.host, port=self.port)
        if utility.has_collection(self.collection_name):
            collection = Collection(self.collection_name)
        else:
            fields = [
                FieldSchema(
                    name="pet_id",
                    dtype=DataType.VARCHAR,
                    is_primary=True,
                    auto_id=False,
                    max_length=64,
                ),
                FieldSchema(name="species", dtype=DataType.VARCHAR, max_length=20),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=512),
                FieldSchema(name="created_at", dtype=DataType.INT64),
            ]
            schema = CollectionSchema(fields, description="Pet face gallery")
            collection = Collection(self.collection_name, schema=schema)
            collection.create_index(
                field_name="embedding",
                index_params={
                    "index_type": MILVUS_INDEX_TYPE,
                    "metric_type": MILVUS_METRIC_TYPE,
                    "params": {"M": 16, "efConstruction": 200},
                },
            )
        collection.load()
        return collection

    def upsert(
        self,
        pet_id: str,
        embedding: np.ndarray | list[float],
        species: str = "cat",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        _ = metadata
        vector = normalize_embedding(embedding).tolist()
        safe_pet_id = pet_id.replace('"', '\\"')
        self.collection.delete(expr=f'pet_id == "{safe_pet_id}"')
        self.collection.insert(
            [[pet_id], [species], [vector], [int(time.time())]]
        )
        self.collection.flush()

    def search(
        self,
        embedding: np.ndarray | list[float],
        top_k: int = 5,
        species: str | None = "cat",
    ) -> list[dict[str, Any]]:
        expr = None
        if species:
            safe_species = species.replace('"', '\\"')
            expr = f'species == "{safe_species}"'
        results = self.collection.search(
            data=[normalize_embedding(embedding).tolist()],
            anns_field="embedding",
            param={
                "metric_type": MILVUS_METRIC_TYPE,
                "params": {"ef": max(32, top_k * 4)},
            },
            limit=top_k,
            expr=expr,
            output_fields=["pet_id", "species", "created_at"],
        )
        items: list[dict[str, Any]] = []
        for hit in results[0]:
            similarity = float(hit.score)
            items.append(
                {
                    "pet_id": hit.entity.get("pet_id"),
                    "species": hit.entity.get("species"),
                    "similarity": round(similarity, 4),
                    "confidence": classify_confidence(similarity),
                    "metadata": {"created_at": hit.entity.get("created_at")},
                }
            )
        return items

    def count(self) -> int:
        self.collection.load()
        return self.collection.num_entities


def create_gallery_backend(
    preferred_backend: str | None = None,
    fallback_to_json: bool = USE_JSON_GALLERY_FALLBACK,
    json_path: str | Path = GALLERY_PATH,
) -> GalleryBackend:
    preferred = (preferred_backend or GALLERY_BACKEND).lower()
    if preferred == "milvus":
        try:
            return MilvusGalleryBackend()
        except Exception:
            if not fallback_to_json:
                raise
    return JsonGalleryBackend(json_path)


def register_pet_by_vector(
    backend: GalleryBackend,
    pet_id: str,
    embedding: np.ndarray | list[float],
    species: str = "cat",
    metadata: dict[str, Any] | None = None,
) -> None:
    backend.upsert(pet_id, embedding, species=species, metadata=metadata)


def search_similar(
    backend: GalleryBackend,
    query_vec: np.ndarray | list[float],
    top_k: int = 5,
    species: str | None = "cat",
) -> list[dict[str, Any]]:
    return backend.search(query_vec, top_k=top_k, species=species)


def create_body_gallery_backend(
    preferred_backend: str | None = None,
    fallback_to_json: bool = USE_JSON_GALLERY_FALLBACK,
    json_path: str | Path = BODY_GALLERY_PATH,
) -> GalleryBackend:
    """Create a gallery backend for body embeddings (separate collection)."""
    preferred = (preferred_backend or GALLERY_BACKEND).lower()
    if preferred == "milvus":
        try:
            return MilvusGalleryBackend(collection_name=MILVUS_BODY_COLLECTION)
        except Exception:
            if not fallback_to_json:
                raise
    return JsonGalleryBackend(json_path)
