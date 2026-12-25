from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors

from src.config import BASE_DIR, DEFAULT_TOP_K, INDEX_CSV_PATH, KMEANS_MODEL_PATH
from src.features import create_sift, deserialize_vector, encode_image_bovw
from src.train_vocab import load_kmeans_model

try:
    import faiss
except ImportError:
    faiss = None

SearchBackend = Literal["sklearn", "faiss"]


def is_faiss_available() -> bool:
    return faiss is not None


@dataclass(frozen=True)
class SearchResult:
    rank: int
    image_id: int
    image_path: Path
    distance: float
    similarity: float
    image: Image.Image | None = None


class ImageSearchEngine:
    def __init__(
        self,
        model_path: Path = KMEANS_MODEL_PATH,
        index_csv_path: Path = INDEX_CSV_PATH,
        backend: SearchBackend = "sklearn",
    ) -> None:
        if backend == "faiss" and not is_faiss_available():
            raise ImportError("Установите FAISS: pip install faiss-cpu")

        self.backend: SearchBackend = backend
        self.kmeans_model = load_kmeans_model(Path(model_path))
        self.vector_dim = int(self.kmeans_model.n_clusters)

        df = pd.read_csv(index_csv_path)
        self.image_ids = df["id"].to_numpy(dtype=np.int64)
        self.image_paths = [(BASE_DIR / Path(p)).resolve() for p in df["image_path"]]

        vectors = np.vstack([deserialize_vector(raw) for raw in df["vector"]]).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = np.ascontiguousarray(vectors / np.where(norms > 0, norms, 1.0), dtype=np.float32)

        if self.backend == "sklearn":
            self._index = NearestNeighbors(metric="cosine", algorithm="brute").fit(self.vectors)
        else:
            self._index = faiss.IndexFlatIP(self.vector_dim)
            self._index.add(self.vectors)

    @property
    def num_images(self) -> int:
        return len(self.image_paths)

    def search(
        self,
        query_image: Path | str | Image.Image,
        top_k: int = DEFAULT_TOP_K,
        load_images: bool = True,
    ) -> list[SearchResult]:
        query_vector = encode_image_bovw(query_image, self.kmeans_model, sift=create_sift())
        if not np.any(query_vector):
            return []

        k = min(top_k, self.num_images)
        query_batch = np.ascontiguousarray(query_vector[np.newaxis, :], dtype=np.float32)

        if self.backend == "sklearn":
            distances_arr, indices_arr = self._index.kneighbors(query_batch, n_neighbors=k)
            indices = indices_arr[0]
            distances = np.clip(distances_arr[0], 0.0, 2.0)
            similarities = 1.0 - distances
        else:
            similarities_arr, indices_arr = self._index.search(query_batch, k)
            indices = indices_arr[0]
            similarities = np.clip(similarities_arr[0], -1.0, 1.0)
            distances = np.clip(1.0 - similarities, 0.0, 2.0)

        results: list[SearchResult] = []
        for rank, (idx, dist, sim) in enumerate(zip(indices, distances, similarities), start=1):
            idx = int(idx)
            img_path = self.image_paths[idx]
            pil_image = None
            if load_images:
                with Image.open(img_path) as img:
                    pil_image = ImageOps.exif_transpose(img).convert("RGB")

            results.append(
                SearchResult(
                    rank=rank,
                    image_id=int(self.image_ids[idx]),
                    image_path=img_path,
                    distance=float(dist),
                    similarity=float(sim),
                    image=pil_image,
                )
            )
        return results