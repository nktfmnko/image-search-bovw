# Image Similarity Search (SIFT + Bag of Visual Words)

Система поиска визуально похожих изображений на основе локальных ключевых точек **SIFT**, подхода **Bag of Visual Words (BoVW)**, поиска ближайших соседей по косинусному расстоянию (**scikit-learn** / **FAISS**) и веб-интерфейса на **Streamlit**.

## Пайплайн работы

1. **Подготовка данных:** загрузка обучающей выборки (`COCO128`) для построения визуального словаря и базы поиска (`Pascal VOC 2007`, 1000+ изображений).
2. **Визуальный словарь:** извлечение 128-мерных дескрипторов SIFT, случайное сэмплирование до 200 000 дескрипторов и кластеризация с помощью `MiniBatchKMeans` (1024 кластера по умолчанию) с сохранением модели в `pickle`.
3. **Кодирование и индексация:** преобразование каждого изображения базы в L2-нормированную гистограмму частот визуальных слов и сохранение таблицы `["id", "image_path", "vector"]` в CSV через `Pandas`.
4. **Поиск топ-K похожих изображений:** кодирование запроса тем же словарём и поиск ближайших векторов по косинусному расстоянию через `sklearn.neighbors.NearestNeighbors` или `FAISS IndexFlatIP`.
5. **Веб-интерфейс:** загрузка пользовательского изображения, настройка числа результатов `K`, выбор бэкенда и отображение сетки результатов в `Streamlit`.

## Установка

Требуется **Python 3.10+**.

```bash
git clone <URL_ВАШЕГО_РЕПОЗИТОРИЯ>
cd image-search-bovw

python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Для ускорения поиска через **FAISS** (опционально):

```bash
pip install faiss-cpu
```
---

## Запуск пайплайна

Все команды выполняются из корневой директории проекта.

### 1. Загрузка датасетов

```bash
# 128 фото COCO128 в data/train_images и 2000 фото Pascal VOC 2007 в data/db_images
python -m src.download_data

# Опционально: загрузить все 5011 изображений Pascal VOC 2007
python -m src.download_data --voc-limit 0 --force
```

### 2. Обучение визуального словаря (K-Means)

```bash
# Обучение на COCO128 (по умолчанию 1024 кластера, до 200 000 дескрипторов)
python -m src.train_vocab

# Опционально: обучение на случайной выборке дескрипторов со всей базы Pascal VOC
python -m src.train_vocab --source db --clusters 1024
```

### 3. Индексация базы изображений

```bash
python -m src.build_index
```

Результат сохраняется в `models/image_index.csv`.

### 4. Проверка поиска из консоли

```bash
# Самопроверка по первому изображению базы (ожидается sim=1.0000 на #1)
python -m src.search

# Поиск по произвольному файлу
python -m src.search --query data/train_images/000000000009.jpg --top-k 5 --backend sklearn

# Поиск с использованием FAISS
python -m src.search --query data/train_images/000000000009.jpg --top-k 5 --backend faiss
```

### 5. Запуск веб-интерфейса Streamlit

```bash
streamlit run app.py
```

После запуска приложение будет доступно по адресу `http://localhost:8501`.
