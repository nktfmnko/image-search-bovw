import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors

from src.config import (
    BASE_DIR,
    DEFAULT_TOP_K,
    FAISS_INDEX_PATH,
    INDEX_CSV_PATH,
    KMEANS_MODEL_PATH,
)
from src.features import create_sift, deserialize_vector, encode_image_bovw
from src.train_vocab import load_kmeans_model

try:
    import faiss
except ImportError:
    faiss = None

SearchBackend = Literal["sklearn", "faiss"]


def is_faiss_available() -> bool:
    return faiss is not None


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)


def resolve_image_path(stored_path: str) -> Path:
    path = Path(stored_path)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


def load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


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
        faiss_index_path: Path | None = FAISS_INDEX_PATH,
    ) -> None:
        if backend not in ("sklearn", "faiss"):
            raise ValueError(f"Неподдерживаемый бэкенд: {backend}")
        if backend == "faiss" and not is_faiss_available():
            raise ImportError(
                "Библиотека faiss не установлена. Установите её: pip install faiss-cpu"
            )

        self.backend: SearchBackend = backend
        self.model_path = Path(model_path)
        self.index_csv_path = Path(index_csv_path)
        self.faiss_index_path = Path(faiss_index_path) if faiss_index_path else None

        self.kmeans_model = load_kmeans_model(self.model_path)
        self.vector_dim = int(self.kmeans_model.n_clusters)

        self.image_ids, self.image_paths, self.vectors = self._load_index_csv(
            self.index_csv_path
        )

        self._nn_index: NearestNeighbors | None = None
        self._faiss_index = None

        if self.backend == "sklearn":
            self._nn_index = NearestNeighbors(metric="cosine", algorithm="brute")
            self._nn_index.fit(self.vectors)
        else:
            self._faiss_index = self._init_faiss_index()

    @property
    def num_images(self) -> int:
        return len(self.image_paths)

    def _load_index_csv(
        self, csv_path: Path
    ) -> tuple[np.ndarray, list[Path], np.ndarray]:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Файл индекса не найден: {csv_path}. Сначала запустите src.build_index."
            )

        df = pd.read_csv(csv_path)
        required_cols = {"id", "image_path", "vector"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"В CSV отсутствуют обязательные колонки: {missing}")
        if df.empty:
            raise RuntimeError(f"CSV-индекс пуст: {csv_path}")

        vectors = np.vstack([deserialize_vector(raw) for raw in df["vector"]])
        if vectors.shape[1] != self.vector_dim:
            raise ValueError(
                f"Несовпадение размерностей: в CSV {vectors.shape[1]}, "
                f"а в модели K-Means {self.vector_dim}. Пересоберите индекс."
            )

        vectors = l2_normalize_rows(vectors)
        image_ids = df["id"].to_numpy(dtype=np.int64)
        image_paths = [resolve_image_path(p) for p in df["image_path"]]
        return image_ids, image_paths, vectors

    def _init_faiss_index(self):
        if self._can_load_cached_faiss():
            index = faiss.read_index(str(self.faiss_index_path))
            if index.ntotal == self.num_images and index.d == self.vector_dim:
                return index

        index = faiss.IndexFlatIP(self.vector_dim)
        index.add(self.vectors)

        if self.faiss_index_path is not None:
            self.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.faiss_index_path))

        return index

    def _can_load_cached_faiss(self) -> bool:
        if self.faiss_index_path is None or not self.faiss_index_path.exists():
            return False
        return self.faiss_index_path.stat().st_mtime >= self.index_csv_path.stat().st_mtime

    def encode_query(
        self, query_image: Path | str | Image.Image | np.ndarray
    ) -> np.ndarray:
        sift = create_sift()
        return encode_image_bovw(
            source=query_image,
            kmeans_model=self.kmeans_model,
            sift=sift,
            norm="l2",
        )

    def search(
        self,
        query_image: Path | str | Image.Image | np.ndarray,
        top_k: int = DEFAULT_TOP_K,
        load_images: bool = True,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("Параметр top_k должен быть больше или равен 1.")

        query_vector = self.encode_query(query_image)
        if not np.any(query_vector):
            return []

        k = min(top_k, self.num_images)
        query_batch = np.ascontiguousarray(query_vector[np.newaxis, :], dtype=np.float32)

        if self.backend == "sklearn":
            distances_arr, indices_arr = self._nn_index.kneighbors(
                query_batch, n_neighbors=k
            )
            indices = indices_arr[0]
            distances = np.clip(distances_arr[0], 0.0, 2.0)
            similarities = 1.0 - distances
        else:
            similarities_arr, indices_arr = self._faiss_index.search(query_batch, k)
            indices = indices_arr[0]
            similarities = np.clip(similarities_arr[0], -1.0, 1.0)
            distances = np.clip(1.0 - similarities, 0.0, 2.0)

        results: list[SearchResult] = []
        for rank, (row_idx, dist, sim) in enumerate(
            zip(indices, distances, similarities), start=1
        ):
            idx = int(row_idx)
            if idx < 0:
                continue

            img_path = self.image_paths[idx]
            pil_image = load_rgb_image(img_path) if load_images else None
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Поиск K похожих изображений по BoVW-индексу."
    )
    parser.add_argument(
        "--query",
        type=Path,
        default=None,
        help="Путь к запросному изображению. Если не указан — берётся первое фото из базы (sanity check).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Количество похожих изображений. По умолчанию: {DEFAULT_TOP_K}.",
    )
    parser.add_argument(
        "--backend",
        choices=("sklearn", "faiss"),
        default="sklearn",
        help="Движок поиска ближайших соседей. По умолчанию: sklearn.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    t0 = time.perf_counter()
    engine = ImageSearchEngine(backend=args.backend)
    t_load = time.perf_counter() - t0

    query_path = args.query if args.query is not None else engine.image_paths[0]
    print(
        f"Движок: {engine.backend} | База: {engine.num_images} фото "
        f"(размерность {engine.vector_dim}) | Инициализация: {t_load:.2f} с"
    )
    print(f"Запрос: {query_path}")

    t1 = time.perf_counter()
    results = engine.search(query_path, top_k=args.top_k, load_images=False)
    t_search = (time.perf_counter() - t1) * 1000

    if not results:
        print("На запросном изображении не найдено ключевых точек SIFT.")
        return

    print(f"Время поиска: {t_search:.1f} мс")
    for res in results:
        print(
            f"  #{res.rank} | id={res.image_id:<4} | "
            f"sim={res.similarity:.4f} | dist={res.distance:.4f} | {res.image_path.name}"
        )


if __name__ == "__main__":
    main()