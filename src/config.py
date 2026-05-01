from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
IMAGE_DIR = BASE_DIR / "images"
ARCHITECTURE_DIR = BASE_DIR / "architecture"

DATA_PATH = DATA_DIR / "creditcard.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_creditcard.csv"
MODEL_PATH = MODEL_DIR / "fraud_detection_model.pkl"
METRICS_PATH = OUTPUT_DIR / "metrics_report.txt"
ALERTS_PATH = OUTPUT_DIR / "simulated_alerts.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
FRAUD_RATIO = 0.015
SYNTHETIC_ROWS = 50000


def create_project_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, IMAGE_DIR, ARCHITECTURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
