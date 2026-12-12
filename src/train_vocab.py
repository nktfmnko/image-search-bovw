import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.config import (
    DB_IMAGES_DIR,
    KMEANS_BATCH_SIZE,
    KMEANS_MODEL_PATH,
    MAX_TRAIN_DESCRIPTORS,
    NUM_CLUSTERS,
    RANDOM_STATE,
    TRAIN_IMAGES_DIR,
)
from src.features import collect_descriptors, list_image_paths


def train_kmeans(
    descriptors: np.ndarray,
    n_clusters: int = NUM_CLUSTERS,
    batch_size: int = KMEANS_BATCH_SIZE,
    random_state: int = RANDOM_STATE,
) -> MiniBatchKMeans:
    if len(descriptors) < n_clusters:
        raise ValueError(
            f"Недостаточно дескрипторов ({len(descriptors)}) для {n_clusters} кластеров."
        )

    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        random_state=random_state,
        n_init="auto",
        reassignment_ratio=0.01,
        verbose=0,
    )
    model.fit(descriptors)
    return model


def save_kmeans_model(model: MiniBatchKMeans, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_kmeans_model(model_path: Path) -> MiniBatchKMeans:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}. Сначала запустите src.train_vocab."
        )
    with open(model_path, "rb") as file:
        return pickle.load(file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обучение визуального словаря (K-Means по SIFT-дескрипторам)."
    )
    parser.add_argument(
        "--source",
        choices=("train", "db"),
        default="train",
        help="Набор изображений: train (COCO128) или db (Pascal VOC, 1000+ фото).",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=NUM_CLUSTERS,
        help=f"Количество кластеров (визуальных слов). По умолчанию: {NUM_CLUSTERS}.",
    )
    parser.add_argument(
        "--max-descriptors",
        type=int,
        default=MAX_TRAIN_DESCRIPTORS,
        help=f"Лимит дескрипторов для обучения. По умолчанию: {MAX_TRAIN_DESCRIPTORS}.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=KMEANS_BATCH_SIZE,
        help=f"Размер батча MiniBatchKMeans. По умолчанию: {KMEANS_BATCH_SIZE}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=KMEANS_MODEL_PATH,
        help=f"Путь сохранения .pkl модели. По умолчанию: {KMEANS_MODEL_PATH}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = TRAIN_IMAGES_DIR if args.source == "train" else DB_IMAGES_DIR
    image_paths = list_image_paths(source_dir)

    if not image_paths:
        raise RuntimeError(f"В папке {source_dir} не найдено изображений.")

    print(f"Источник данных: {source_dir} ({len(image_paths)} изображений)")

    t0 = time.perf_counter()
    descriptors, total_extracted = collect_descriptors(
        image_paths=image_paths,
        max_descriptors=args.max_descriptors,
        seed=RANDOM_STATE,
    )
    t_extract = time.perf_counter() - t0
    print(
        f"Извлечено всего: {total_extracted:,} | "
        f"Передано в обучение: {len(descriptors):,} (форма {descriptors.shape}, {t_extract:.1f} с)"
    )

    print(
        f"Обучение MiniBatchKMeans (clusters={args.clusters}, batch_size={args.batch_size})..."
    )
    t1 = time.perf_counter()
    model = train_kmeans(
        descriptors=descriptors,
        n_clusters=args.clusters,
        batch_size=args.batch_size,
        random_state=RANDOM_STATE,
    )
    t_fit = time.perf_counter() - t1

    save_kmeans_model(model, args.output)
    size_mb = args.output.stat().st_size / (1024 * 1024)

    print(f"Обучение завершено за {t_fit:.1f} с | Inertia: {model.inertia_:,.1f}")
    print(f"Модель сохранена: {args.output} ({size_mb:.2f} МБ)")


if __name__ == "__main__":
    main()