from functools import lru_cache
from pathlib import Path
from typing import Union

from PIL import Image

from .config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEVICE,
    MODEL_PATH,
)
from .splitter import split_3x3

ImageLike = Union[str, Path, Image.Image]


def _build_model():
    """Construct the YOLO model. Separate function so tests can patch it."""
    from ultralytics import YOLO

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run scripts/train.py first to produce a trained model."
        )
    model = YOLO(str(MODEL_PATH))
    model.to(DEVICE)
    return model


@lru_cache(maxsize=1)
def _get_model():
    """Lazy-load the model; cache the result for the lifetime of the process."""
    return _build_model()


def _load_image(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def find_cells(
    image: ImageLike,
    query: str,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> list[int]:
    """Find cells in a 3x3 captcha that match the given class query.

    Args:
        image: Path, str, or PIL Image of a 3x3 captcha grid.
        query: Class name to search for (must match a class the model was trained on).
        threshold: Minimum confidence to consider a cell a match. Inclusive.

    Returns:
        Sorted list of cell positions (1-9, top-left to bottom-right) that match.
        Empty list if no cell matches.

    Raises:
        ValueError: If `query` is not a class known to the model.
        FileNotFoundError: If the trained model is missing.
    """
    model = _get_model()
    img = _load_image(image)
    cells = split_3x3(img)

    class_names = list(model.names.values())
    if query not in class_names:
        raise ValueError(
            f"Class {query!r} not found in model. Available classes: {class_names}"
        )

    target_idx = class_names.index(query)
    results = model.predict(cells, device=DEVICE, verbose=False)

    matched: list[int] = []
    for cell_pos, result in enumerate(results, start=1):
        confidence = result.probs.data[target_idx].item()
        if confidence >= threshold:
            matched.append(cell_pos)
    return matched
