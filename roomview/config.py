"""Settings, all overridable from the environment or a .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")          # the depth network is chatty

DATA_DIR = Path(os.getenv("ROOMVIEW_DATA", ROOT / "data"))
MODEL_DIR = os.getenv("ROOMVIEW_MODELS")  # optional folder with pre-downloaded weights
POSE_MODEL = os.getenv("ROOMVIEW_POSE_MODEL", "DA3-BASE")
METRIC_MODEL = os.getenv("ROOMVIEW_METRIC_MODEL", "DA3METRIC-LARGE")
CLAUDE_MODEL = os.getenv("ROOMVIEW_CLAUDE_MODEL", "claude-opus-5-6")

# More frames cover the room better but cost time (attention is quadratic in frames).
# 24 to 48, by how much the camera moved, unless set here.
MAX_FRAMES = int(os.getenv("ROOMVIEW_FRAMES", "0"))
METRIC_FRAMES = int(os.getenv("ROOMVIEW_METRIC_FRAMES", "6"))
PROCESS_RES = int(os.getenv("ROOMVIEW_RES", "504"))

# After the room is built, Claude compares it with the video and repairs it, at most this often.
REPAIR_ROUNDS = int(os.getenv("ROOMVIEW_REPAIR_ROUNDS", "4"))

M_TO_FT = 3.280839895
