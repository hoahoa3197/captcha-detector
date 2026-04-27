import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "best.pt"
MODEL_PATH = Path(os.environ.get("CAPTCHA_DETECTOR_MODEL_PATH", str(DEFAULT_MODEL_PATH)))

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
GRID_SIZE = 3
IMG_SIZE = 224
