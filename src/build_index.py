import argparse
import time
from pathlib import Path
from typing import Literal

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

INDEX_COLUMNS = ("id", "image_path", "vector")


def to_storage_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def build_image_index(
    images_dir: Path = DB_IMAGES_DIR,
    model_path: Path = KMEANS_MODEL_PATH,
    output_csv_path: Path = INDEX_CSV_PATH,
    norm: Literal["l2", "l1"] = "l2",
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    kmeans_model = load_kmeans_model(model_path)
    image_paths = list_image_paths(images_dir)

    if not image_paths:
        raise RuntimeError(f"В директории {images_dir} не найдено изображений.")

    sift = create_sift()
    records: list[dict[str, int | str]] = []
    non_zero_counts: list[int] = []
    skipped_errors = 0
    skipped_empty = 0

    t0 = time.perf_counter()
    for path in tqdm(image_paths, desc="Индексация базы", unit="img"):
        try:
            vector = encode_image_bovw(
                source=path,
                kmeans_model=kmeans_model,
                sift=sift,
                norm=norm,
            )
        except Exception as exc:
            skipped_errors += 1
            tqdm.write(f"[Предупреждение] Ошибка чтения {path.name}: {exc}")
            continue

        active_words = int(np.count_nonzero(vector))
        if active_words == 0:
            skipped_empty += 1
            continue

        records.append(
            {
                "id": len(records),
                "image_path": to_storage_path(path),
                "vector": serialize_vector(vector),
            }
        )
        non_zero_counts.append(active_words)

    if not records:
        raise RuntimeError("Не удалось проиндексировать ни одного изображения.")

    df = pd.DataFrame(records, columns=list(INDEX_COLUMNS))
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False, encoding="utf-8")

    elapsed = time.perf_counter() - t0
    stats = {
        "indexed": len(df),
        "skipped_errors": skipped_errors,
        "skipped_empty": skipped_empty,
        "vector_dim": int(kmeans_model.n_clusters),
        "avg_active_words": float(np.mean(non_zero_counts)),
        "elapsed_sec": elapsed,
        "file_size_mb": output_csv_path.stat().st_size / (1024 * 1024),
    }
    return df, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Построение CSV-индекса BoVW-векторов для базы изображений."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DB_IMAGES_DIR,
        help=f"Папка с базой изображений. По умолчанию: {DB_IMAGES_DIR}.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=KMEANS_MODEL_PATH,
        help=f"Путь к обученной модели K-Means (.pkl). По умолчанию: {KMEANS_MODEL_PATH}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=INDEX_CSV_PATH,
        help=f"Путь сохранения CSV-базы. По умолчанию: {INDEX_CSV_PATH}.",
    )
    parser.add_argument(
        "--norm",
        choices=("l2", "l1"),
        default="l2",
        help="Тип нормировки гистограммы BoVW. По умолчанию: l2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Модель словаря: {args.model}")
    print(f"База изображений: {args.images_dir}")

    _, stats = build_image_index(
        images_dir=args.images_dir,
        model_path=args.model,
        output_csv_path=args.output,
        norm=args.norm,
    )

    print(
        f"Готово за {stats['elapsed_sec']:.1f} с | "
        f"Проиндексировано: {stats['indexed']} | "
        f"Размерность вектора: {stats['vector_dim']}"
    )
    print(
        f"Среднее число активных визуальных слов на фото: "
        f"{stats['avg_active_words']:.1f} / {stats['vector_dim']}"
    )
    if stats["skipped_errors"] or stats["skipped_empty"]:
        print(
            f"Пропущено — ошибки чтения: {stats['skipped_errors']}, "
            f"без ключевых точек: {stats['skipped_empty']}"
        )
    print(f"Индекс сохранён: {args.output} ({stats['file_size_mb']:.2f} МБ)")


if __name__ == "__main__":
    main()