"""Environment-driven settings for the dashboard (see .env.example)."""
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


def _bool(name, default="false"):
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y"}


MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(ROOT_DIR, "weights", "best.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.7"))

_cam = os.getenv("CAMERA_SOURCE", "0")
CAMERA_SOURCE = int(_cam) if _cam.isdigit() else _cam

UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
LOG_DIR = os.path.join(ROOT_DIR, "logs")
MAX_UPLOAD_MB = 200
ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv"}

ALERT_ENABLED = _bool("ALERT_ENABLED")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
ALERT_TO = [a.strip() for a in os.getenv("ALERT_TO", "").split(",") if a.strip()]
ALERT_COOLDOWN_SEC = int(os.getenv("ALERT_COOLDOWN_SEC", "60"))

for d in (UPLOAD_DIR, OUTPUT_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)
