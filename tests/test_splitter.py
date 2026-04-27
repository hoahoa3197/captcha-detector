from PIL import Image
import pytest

from captcha_detector.splitter import split_3x3


def _make_grid_image(size: int = 300) -> Image.Image:
    """Create a 3x3 grid where each cell is a unique solid color."""
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
    ]
    img = Image.new("RGB", (size, size))
    cell = size // 3
    for idx, color in enumerate(colors):
        r, c = divmod(idx, 3)
        for x in range(c * cell, (c + 1) * cell):
            for y in range(r * cell, (r + 1) * cell):
                img.putpixel((x, y), color)
    return img


def test_split_3x3_returns_nine_cells():
    img = _make_grid_image(300)
    cells = split_3x3(img)
    assert len(cells) == 9


def test_split_3x3_cell_dimensions():
    img = _make_grid_image(300)
    cells = split_3x3(img)
    for cell in cells:
        assert cell.size == (100, 100)


def test_split_3x3_cell_order_top_left_to_bottom_right():
    img = _make_grid_image(300)
    cells = split_3x3(img)
    expected_colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
    ]
    for cell, expected in zip(cells, expected_colors):
        center = cell.getpixel((50, 50))
        assert center == expected


def test_split_3x3_handles_non_divisible_size():
    # 301 // 3 = 100, last pixel column is dropped
    img = _make_grid_image(301)
    cells = split_3x3(img)
    assert len(cells) == 9
    for cell in cells:
        assert cell.size == (100, 100)


def test_split_3x3_rejects_non_image():
    with pytest.raises(TypeError):
        split_3x3("not an image")
