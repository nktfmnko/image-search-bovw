from pathlib import Path
from typing import Iterable, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans, MiniBatchKMeans
from tqdm import tqdm

from src.config import MAX_TRAIN_DESCRIPTORS, RANDOM_STATE, SUPPORTED_EXTENSIONS

SIFT_DESCRIPTOR_DIM = 128


def list_image_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Директория не найдена: {directory}")

    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def create_sift(n_features: int = 0) -> cv2.SIFT:
    return cv2.SIFT_create(nfeatures=n_features)


def load_image_gray(
    source: Path | str | Image.Image | np.ndarray,
    max_side: int | None = None,
) -> np.ndarray:
    if isinstance(source, (str, Path)):
        with Image.open(source) as img:
            gray_img = ImageOps.exif_transpose(img).convert("L")
            gray = np.asarray(gray_img, dtype=np.uint8)
    elif isinstance(source, Image.Image):
        gray_img = ImageOps.exif_transpose(source).convert("L")
        gray = np.asarray(gray_img, dtype=np.uint8)
    elif isinstance(source, np.ndarray):
        if source.ndim == 2:
            gray = source
        elif source.ndim == 3 and source.shape[2] == 3:
            gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        elif source.ndim == 3 and source.shape[2] == 4:
            gray = cv2.cvtColor(source, cv2.COLOR_RGBA2GRAY)
        else:
            raise ValueError(f"Неподдерживаемая форма массива изображения: {source.shape}")
        gray = gray.astype(np.uint8, copy=False)
    else:
        raise TypeError(f"Неподдерживаемый тип источника изображения: {type(source)}")

    if max_side is not None:
        height, width = gray.shape[:2]
        longest = max(height, width)
        if longest > max_side:
            scale = max_side / longest
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)

    return gray


def extract_sift_descriptors(
    source: Path | str | Image.Image | np.ndarray,
    sift: cv2.SIFT | None = None,
    max_side: int | None = None,
) -> np.ndarray:
    detector = sift if sift is not None else create_sift()
    gray = load_image_gray(source, max_side=max_side)

    _, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, SIFT_DESCRIPTOR_DIM), dtype=np.float32)

    return np.ascontiguousarray(descriptors, dtype=np.float32)


def collect_descriptors(
    image_paths: Iterable[Path],
    max_descriptors: int | None = MAX_TRAIN_DESCRIPTORS,
    seed: int = RANDOM_STATE,
    max_side: int | None = None,
) -> tuple[np.ndarray, int]:
    paths = list(image_paths)
    sift = create_sift()
    collected: list[np.ndarray] = []
    skipped = 0

    for path in tqdm(paths, desc="Извлечение SIFT", unit="img"):
        try:
            descriptors = extract_sift_descriptors(path, sift=sift, max_side=max_side)
        except Exception as exc:
            skipped += 1
            tqdm.write(f"[Предупреждение] Пропущен файл {path.name}: {exc}")
            continue

        if len(descriptors) > 0:
            collected.append(descriptors)
        else:
            skipped += 1

    if not collected:
        raise RuntimeError("Не удалось извлечь ни одного SIFT-дескриптора.")

    all_descriptors = np.vstack(collected)
    total_extracted = len(all_descriptors)

    if max_descriptors is not None and total_extracted > max_descriptors:
        rng = np.random.default_rng(seed)
        indices = rng.choice(total_extracted, size=max_descriptors, replace=False)
        all_descriptors = np.ascontiguousarray(all_descriptors[indices], dtype=np.float32)

    if skipped:
        print(f"Пропущено изображений (ошибка чтения или 0 ключевых точек): {skipped}")

    return all_descriptors, total_extracted


def encode_image_bovw(
    source: Path | str | Image.Image | np.ndarray,
    kmeans_model: MiniBatchKMeans | KMeans,
    sift: cv2.SIFT | None = None,
    max_side: int | None = None,
    norm: Literal["l2", "l1"] = "l2",
) -> np.ndarray:
    n_clusters = int(kmeans_model.n_clusters)
    descriptors = extract_sift_descriptors(source, sift=sift, max_side=max_side)

    if len(descriptors) == 0:
        return np.zeros(n_clusters, dtype=np.float32)

    expected_dtype = kmeans_model.cluster_centers_.dtype
    if descriptors.dtype != expected_dtype:
        descriptors = descriptors.astype(expected_dtype, copy=False)

    cluster_ids = kmeans_model.predict(descriptors)
    histogram = np.bincount(cluster_ids, minlength=n_clusters).astype(np.float32)

    if norm == "l2":
        denom = float(np.linalg.norm(histogram))
    elif norm == "l1":
        denom = float(histogram.sum())
    else:
        raise ValueError(f"Неподдерживаемый тип нормировки: {norm}")

    if denom > 0.0:
        histogram /= denom

    return histogram


def serialize_vector(vector: np.ndarray) -> str:
    return " ".join(f"{value:.6g}" for value in vector.tolist())


def deserialize_vector(raw: str) -> np.ndarray:
    return np.fromstring(raw, sep=" ", dtype=np.float32)