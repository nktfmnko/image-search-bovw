from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
TRAIN_IMAGES_DIR = DATA_DIR / "train_images"
DB_IMAGES_DIR = DATA_DIR / "db_images"

MODELS_DIR = BASE_DIR / "models"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_vocab.pkl"
INDEX_CSV_PATH = MODELS_DIR / "image_index.csv"
FAISS_INDEX_PATH = MODELS_DIR / "image_index.faiss"

NUM_CLUSTERS = 1024
MAX_TRAIN_DESCRIPTORS = 200_000
KMEANS_BATCH_SIZE = 4096
RANDOM_STATE = 42

DEFAULT_TOP_K = 5
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".bmp"}