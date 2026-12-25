import pickle
from pathlib import Path

from sklearn.cluster import MiniBatchKMeans

from src.config import (
    KMEANS_BATCH_SIZE,
    KMEANS_MODEL_PATH,
    MAX_TRAIN_DESCRIPTORS,
    NUM_CLUSTERS,
    RANDOM_STATE,
    TRAIN_IMAGES_DIR,
)
from src.features import collect_descriptors, list_image_paths


def load_kmeans_model(model_path: Path) -> MiniBatchKMeans:
    with open(model_path, "rb") as file:
        return pickle.load(file)


def main() -> None:
    image_paths = list_image_paths(TRAIN_IMAGES_DIR)
    descriptors, total_extracted = collect_descriptors(
        image_paths,
        max_descriptors=MAX_TRAIN_DESCRIPTORS,
        seed=RANDOM_STATE,
    )
    print(f"Извлечено: {total_extracted:,} дескрипторов (в обучение: {len(descriptors):,})")

    model = MiniBatchKMeans(
        n_clusters=NUM_CLUSTERS,
        batch_size=KMEANS_BATCH_SIZE,
        random_state=RANDOM_STATE,
        n_init="auto",
    )
    model.fit(descriptors)

    KMEANS_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(KMEANS_MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    print(f"Модель сохранена: {KMEANS_MODEL_PATH}")


if __name__ == "__main__":
    main()