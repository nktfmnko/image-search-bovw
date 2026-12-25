import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import BASE_DIR, DB_IMAGES_DIR, INDEX_CSV_PATH, KMEANS_MODEL_PATH
from src.features import (
    create_sift,
    encode_image_bovw,
    list_image_paths,
    serialize_vector,
)
from src.train_vocab import load_kmeans_model


def main() -> None:
    kmeans_model = load_kmeans_model(KMEANS_MODEL_PATH)
    image_paths = list_image_paths(DB_IMAGES_DIR)
    sift = create_sift()

    records = []
    skipped = 0

    for path in tqdm(image_paths, desc="Индексация базы", unit="img"):
        try:
            vector = encode_image_bovw(path, kmeans_model, sift=sift)
        except Exception as exc:
            skipped += 1
            tqdm.write(f"[Пропуск] {path.name}: {exc}")
            continue

        if not np.any(vector):
            skipped += 1
            continue

        records.append(
            {
                "id": len(records),
                "image_path": path.relative_to(BASE_DIR).as_posix(),
                "vector": serialize_vector(vector),
            }
        )

    INDEX_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=["id", "image_path", "vector"])
    df.to_csv(INDEX_CSV_PATH, index=False, encoding="utf-8")

    print(f"Готово: проиндексировано {len(df)} фото (пропущено: {skipped})")
    print(f"Индекс сохранён: {INDEX_CSV_PATH}")


if __name__ == "__main__":
    main()