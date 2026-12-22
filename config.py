"""SENTINEL AI configuration. Secrets come from .env only."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"            # trained pipelines (.pkl), created automatically
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR.mkdir(exist_ok=True)
DB_PATH = BASE_DIR / "sentinel.db"          # created automatically

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_TRAIN_ROWS = int(os.getenv("MAX_TRAIN_ROWS", "150000"))  # cap for fast model comparison
MAX_EMAIL_CHARS = 20000
MAX_URL_CHARS = 2048

# Dataset discovery: a CSV in dataset/ belongs to an engine when its file name
# contains one of `include` and none of `exclude` (rename your downloads accordingly).
ENGINES = {
    "email": {
        "title": "Email Threat Detection",
        "artifact": MODELS_DIR / "email_model.pkl",
        "include": ("email",), "exclude": ("url",),
    },
    "url_features": {
        "title": "URL Feature Detection",
        "artifact": MODELS_DIR / "url_features_model.pkl",
        "include": ("feature",), "exclude": (),
    },
    "malicious_url": {
        "title": "Malicious URL Intelligence",
        "artifact": MODELS_DIR / "malicious_url_model.pkl",
        "include": ("malicious",), "exclude": (),
    },
}

MONGO_URI = os.getenv('MONGO_URI', 'mongodb+srv://Raunak_Singh:Raunak7600@pharmashield.fbys723.mongodb.net').strip()
MONGO_DB_NAME = os.getenv('MONGO_DB_NAME', 'THREATIX-AI').strip()
