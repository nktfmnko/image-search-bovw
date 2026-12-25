from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from src.config import MAX_TRAIN_DESCRIPTORS, RANDOM_STATE, SUPPORTED_EXTENSIONS


def list_image_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Директория не найдена: {directory}")
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def create_sift() -> cv2.SIFT:
    return cv2.SIFT_create()


def load_image_gray(source: Path | str | Image.Image) -> np.ndarray:
    if isinstance(source, (str, Path)):
        gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Не удалось прочитать изображение: {source}")
        return gray

    if isinstance(source, Image.Image):
        return np.asarray(ImageOps.exif_transpose(source).convert("L"), dtype=np.uint8)


def extract_sift_descriptors(
    source: Path | str | Image.Image,
    sift: cv2.SIFT | None = None,
) -> np.ndarray:
    detector = sift or create_sift()
    gray = load_image_gray(source)
    _, descriptors = detector.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)
    return np.ascontiguousarray(descriptors, dtype=np.float32)


def collect_descriptors(
    image_paths: list[Path],
    max_descriptors: int | None = MAX_TRAIN_DESCRIPTORS,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, int]:
    sift = create_sift()
    collected = []

    for path in tqdm(image_paths, desc="Извлечение SIFT", unit="img"):
        try:
            desc = extract_sift_descriptors(path, sift=sift)
            if len(desc) > 0:
                collected.append(desc)
        except Exception as exc:
            tqdm.write(f"[Пропуск] {path.name}: {exc}")

    if not collected:
        raise RuntimeError("Не удалось извлечь ни одного SIFT-дескриптора.")

    all_descriptors = np.vstack(collected)
    total_extracted = len(all_descriptors)

    if max_descriptors is not None and total_extracted > max_descriptors:
        rng = np.random.default_rng(seed)
        indices = rng.choice(total_extracted, size=max_descriptors, replace=False)
        all_descriptors = np.ascontiguousarray(all_descriptors[indices], dtype=np.float32)

    return all_descriptors, total_extracted


def encode_image_bovw(
    source: Path | str | Image.Image,
    kmeans_model: MiniBatchKMeans,
    sift: cv2.SIFT | None = None,
) -> np.ndarray:
    n_clusters = int(kmeans_model.n_clusters)
    descriptors = extract_sift_descriptors(source, sift=sift)

    if len(descriptors) == 0:
        return np.zeros(n_clusters, dtype=np.float32)

    cluster_ids = kmeans_model.predict(descriptors)
    histogram = np.bincount(cluster_ids, minlength=n_clusters).astype(np.float32)

    norm = float(np.linalg.norm(histogram))
    if norm > 0.0:
        histogram /= norm
    return histogram


def serialize_vector(vector: np.ndarray) -> str:
    return " ".join(f"{v:.6g}" for v in vector.tolist())


def deserialize_vector(raw: str) -> np.ndarray:
    return np.fromstring(raw, sep=" ", dtype=np.float32)