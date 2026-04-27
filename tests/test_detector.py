from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

from captcha_detector.detector import _get_model, find_cells


def _make_blank_image(size: int = 300) -> Image.Image:
    return Image.new("RGB", (size, size), color=(128, 128, 128))


def _make_mock_model(class_names, per_cell_probs):
    """Build a mock YOLO model.

    class_names: list[str] like ['calculator', 'pencil']
    per_cell_probs: list of 9 lists, each list is the probs over class_names

    The detector code reads `result.probs.data[idx].item()`. We use a real torch
    tensor for `.data` so indexing + .item() behave authentically.
    """
    model = MagicMock()
    model.names = {i: name for i, name in enumerate(class_names)}

    results = []
    for probs in per_cell_probs:
        result = MagicMock()
        result.probs = MagicMock()
        result.probs.data = torch.tensor(probs, dtype=torch.float32)
        results.append(result)
    model.predict.return_value = results
    return model


def test_find_cells_returns_matching_positions():
    # Cell 1, 4, 5 have high calculator probability
    probs = [
        [0.9, 0.1],  # cell 1
        [0.2, 0.8],  # cell 2
        [0.3, 0.7],  # cell 3
        [0.85, 0.15],  # cell 4
        [0.6, 0.4],  # cell 5  (above threshold 0.5)
        [0.1, 0.9],  # cell 6
        [0.2, 0.8],  # cell 7
        [0.3, 0.7],  # cell 8
        [0.4, 0.6],  # cell 9
    ]
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        result = find_cells(_make_blank_image(), query="calculator", threshold=0.5)

    assert result == [1, 4, 5]


def test_find_cells_returns_empty_when_no_match():
    probs = [[0.1, 0.9]] * 9
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        result = find_cells(_make_blank_image(), query="calculator")

    assert result == []


def test_find_cells_invalid_query_raises():
    probs = [[0.5, 0.5]] * 9
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        with pytest.raises(ValueError, match="not_a_class"):
            find_cells(_make_blank_image(), query="not_a_class")


def test_find_cells_threshold_is_inclusive():
    # exactly 0.5 — should match with default threshold
    probs = [[0.5, 0.5]] * 9
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        result = find_cells(_make_blank_image(), query="calculator", threshold=0.5)

    assert result == [1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_find_cells_accepts_pil_image_and_path(tmp_path):
    probs = [[0.9, 0.1]] * 9
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        # PIL image input
        result_img = find_cells(_make_blank_image(), query="calculator")
        assert result_img == [1, 2, 3, 4, 5, 6, 7, 8, 9]

        # Path input - same patch active, model already cached
        path = tmp_path / "test.png"
        _make_blank_image().save(path)
        result_path = find_cells(path, query="calculator")
        assert result_path == [1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_find_cells_threshold_excludes_below():
    # confidence just below threshold should NOT match - locks down `>=` semantics
    probs = [[0.4999, 0.5001]] * 9
    mock_model = _make_mock_model(["calculator", "pencil"], probs)

    _get_model.cache_clear()
    with patch("captcha_detector.detector._build_model", return_value=mock_model):
        result = find_cells(_make_blank_image(), query="calculator", threshold=0.5)

    assert result == []


def test_find_cells_raises_when_model_missing(monkeypatch, tmp_path):
    from captcha_detector import detector as detector_mod

    _get_model.cache_clear()
    monkeypatch.setattr(detector_mod, "MODEL_PATH", tmp_path / "nope" / "best.pt")
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        find_cells(_make_blank_image(), query="calculator")


def test_public_api_exports_find_cells():
    import captcha_detector

    assert hasattr(captcha_detector, "find_cells")
    assert captcha_detector.find_cells is find_cells
