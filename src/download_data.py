import argparse
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from src.config import (
    DATA_DIR,
    DB_IMAGES_DIR,
    RANDOM_STATE,
    SUPPORTED_EXTENSIONS,
    TRAIN_IMAGES_DIR,
)

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
VOC2007_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtrainval_06-Nov-2007.zip"


def download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        content_length = response.headers.get("Content-Length")
        total_size = int(content_length) if content_length else None

        with (
            open(dest_path, "wb") as out_file,
            tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Загрузка {dest_path.name}",
            ) as progress,
        ):
            while chunk := response.read(1024 * 64):
                out_file.write(chunk)
                progress.update(len(chunk))


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(
        1
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_images_from_zip(
    zip_path: Path,
    dest_dir: Path,
    required_subpath: str,
    limit: int | None = None,
    seed: int = RANDOM_STATE,
) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in info.filename
            and required_subpath in info.filename
            and Path(info.filename).suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        members.sort(key=lambda info: info.filename)
        if limit is not None and 0 < limit < len(members):
            rng = random.Random(seed)
            members = rng.sample(members, limit)

        for info in tqdm(members, desc=f"Распаковка в {dest_dir.name}", unit="img"):
            target_path = dest_dir / Path(info.filename).name
            with zf.open(info) as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

    return len(members)


def prepare_dataset(
    name: str,
    url: str,
    archive_name: str,
    dest_dir: Path,
    required_subpath: str,
    limit: int | None = None,
    force: bool = False,
    keep_archives: bool = False,
) -> None:
    existing = count_images(dest_dir)
    if existing > 0 and not force:
        print(f"[{name}] Пропущено: в {dest_dir} уже есть {existing} изображений.")
        return

    if force and dest_dir.exists():
        shutil.rmtree(dest_dir)

    archive_path = DATA_DIR / archive_name
    try:
        if not archive_path.exists():
            download_file(url, archive_path)
        extracted = extract_images_from_zip(
            zip_path=archive_path,
            dest_dir=dest_dir,
            required_subpath=required_subpath,
            limit=limit,
        )
        print(f"[{name}] Готово: сохранено {extracted} изображений в {dest_dir}")
    finally:
        if archive_path.exists() and not keep_archives:
            archive_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Загрузка COCO128 (train) и Pascal VOC 2007 (база поиска)."
    )
    parser.add_argument(
        "--voc-limit",
        type=int,
        default=2000,
        help="Сколько изображений взять из Pascal VOC (0 — все 5011). По умолчанию: 2000.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезаписать уже скачанные папки с изображениями.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Не удалять временные .zip архивы после распаковки.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    voc_limit = None if args.voc_limit == 0 else args.voc_limit

    prepare_dataset(
        name="COCO128",
        url=COCO128_URL,
        archive_name="coco128.zip",
        dest_dir=TRAIN_IMAGES_DIR,
        required_subpath="images/",
        force=args.force,
        keep_archives=args.keep_archives,
    )

    prepare_dataset(
        name="Pascal VOC 2007",
        url=VOC2007_URL,
        archive_name="VOCtrainval_06-Nov-2007.zip",
        dest_dir=DB_IMAGES_DIR,
        required_subpath="JPEGImages/",
        limit=voc_limit,
        force=args.force,
        keep_archives=args.keep_archives,
    )


if __name__ == "__main__":
    main()