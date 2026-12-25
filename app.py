import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from src.config import (
    DEFAULT_TOP_K,
    INDEX_CSV_PATH,
    KMEANS_MODEL_PATH,
)
from src.search import ImageSearchEngine, SearchBackend, is_faiss_available

st.set_page_config(
    page_title="Поиск похожих изображений (BoVW)",
    page_icon="🔍",
    layout="wide",
)


def show_image(image: Image.Image, caption: str | None = None) -> None:
    major_minor = tuple(int(part) for part in st.__version__.split(".")[:2])
    if major_minor >= (1, 50):
        st.image(image, caption=caption, width="stretch")
    elif major_minor >= (1, 40):
        st.image(image, caption=caption, use_container_width=True)
    else:
        st.image(image, caption=caption, use_column_width=True)


@st.cache_resource(show_spinner="Загрузка словаря K-Means и индекса базы...")
def load_search_engine(
    backend: SearchBackend,
    model_path_str: str,
    index_csv_path_str: str,
) -> ImageSearchEngine:
    return ImageSearchEngine(
        model_path=Path(model_path_str),
        index_csv_path=Path(index_csv_path_str),
        backend=backend,
    )


def load_uploaded_image(uploaded_file) -> Image.Image:
    uploaded_file.seek(0)
    with Image.open(uploaded_file) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def render_sidebar() -> tuple[SearchBackend, int, int]:
    st.sidebar.header("Настройки поиска")

    faiss_ready = is_faiss_available()
    backend_options: list[SearchBackend] = ["sklearn", "faiss"] if faiss_ready else [
        "sklearn",
    ]
    backend: SearchBackend = st.sidebar.radio(
        "Движок ближайших соседей",
        options=backend_options,
        format_func=lambda
            b: "scikit-learn (NearestNeighbors)" if b == "sklearn" else "FAISS ("
                                                                        "IndexFlatIP)",
    )

    if not faiss_ready:
        st.sidebar.caption(
            "FAISS не установлен. Для переключения выполните: `pip install faiss-cpu`.",
        )

    top_k = st.sidebar.slider(
        "Количество результатов (K)",
        min_value=1,
        max_value=20,
        value=DEFAULT_TOP_K,
        step=1,
    )

    num_cols = st.sidebar.slider(
        "Колонок в сетке выдачи",
        min_value=2,
        max_value=5,
        value=3,
        step=1,
    )

    return backend, top_k, num_cols


def check_artifacts() -> list[str]:
    missing: list[str] = []
    if not KMEANS_MODEL_PATH.exists():
        missing.append(
            f"Модель словаря не найдена: `{KMEANS_MODEL_PATH}` (запустите `python -m "
            f"src.train_vocab`)",
        )
    if not INDEX_CSV_PATH.exists():
        missing.append(
            f"Индекс базы не найден: `{INDEX_CSV_PATH}` (запустите `python -m "
            f"src.build_index`)",
        )
    return missing


def main() -> None:
    st.title("Поиск похожих изображений (SIFT + Bag of Visual Words)")
    st.write(
        "Загрузите изображение, чтобы найти наиболее похожие снимки из "
        "проиндексированной базы "
        "по косинусному расстоянию между нормированными гистограммами визуальных слов.",
    )

    backend, top_k, num_cols = render_sidebar()

    missing_artifacts = check_artifacts()
    if missing_artifacts:
        for msg in missing_artifacts:
            st.error(msg)
        st.stop()

    try:
        engine = load_search_engine(
            backend=backend,
            model_path_str=str(KMEANS_MODEL_PATH),
            index_csv_path_str=str(INDEX_CSV_PATH)
        )
    except Exception as exc:
        st.error(f"Не удалось инициализировать поисковый движок: {exc}")
        st.stop()

    st.sidebar.divider()
    st.sidebar.subheader("Статистика базы")
    st.sidebar.metric("Изображений в базе", f"{engine.num_images:,}")
    st.sidebar.metric("Визуальных слов (K-Means)", f"{engine.vector_dim:,}")
    st.sidebar.caption(f"Активный бэкенд: `{engine.backend}`")

    uploaded_file = st.file_uploader(
        "Выберите изображение для поиска",
        type=["png", "jpg", "jpeg", "webp", "tiff"],
    )

    if uploaded_file is None:
        st.info(
            "Загрузите файл изображения (PNG, JPG, WEBP или TIFF), чтобы начать поиск.",
        )
        return

    try:
        query_image = load_uploaded_image(uploaded_file)
    except Exception as exc:
        st.error(f"Ошибка при чтении файла: {exc}")
        return

    query_col, info_col = st.columns([1, 2])
    with query_col:
        st.subheader("Запрос")
        show_image(
            query_image,
            caption=f"{uploaded_file.name} ({query_image.width}x{query_image.height})",
        )

    with st.spinner("Извлечение SIFT-признаков и поиск ближайших соседей..."):
        t0 = time.perf_counter()
        results = engine.search(query_image, top_k=top_k, load_images=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000

    with info_col:
        st.subheader("Параметры выдачи")
        m1, m2, m3 = st.columns(3)
        m1.metric("Найдено", len(results))
        m2.metric("Время поиска", f"{elapsed_ms:.1f} мс")
        m3.metric("Бэкенд", engine.backend)

        if not results:
            st.warning(
                "На изображении не обнаружено ключевых точек SIFT (например, слишком "
                "однотонный "
                "или размытый кадр). Попробуйте другое изображение.",
            )
            return

    st.divider()
    st.subheader(f"Топ-{len(results)} похожих изображений")

    for row_start in range(0, len(results), num_cols):
        row_items = results[row_start: row_start + num_cols]
        cols = st.columns(num_cols)
        for col, item in zip(cols, row_items):
            with col:
                if item.image is not None:
                    show_image(
                        item.image,
                        caption=f"#{item.rank} · {item.image_path.name}",
                    )
                else:
                    st.warning(f"Файл недоступен: {item.image_path.name}")

                st.caption(
                    f"Сходство: **{item.similarity:.4f}** | "
                    f"Расстояние: `{item.distance:.4f}` | ID: `{item.image_id}`",
                )


if __name__ == "__main__":
    main()
