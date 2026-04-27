# captcha-detector

> **YOLO26-based classifier for 3×3 image captchas.** Cho 1 ảnh captcha + 1 query class (`"calculator"`, `"pencil"`, ...), trả về danh sách ô (1–9) chứa object.

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26-0CA5E9)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

```python
from captcha_detector import find_cells

find_cells("captcha.png", query="calculator")
# → [4, 5, 6]
```

Quy ước đánh số ô (trái-trên → phải-dưới):

```
┌───┬───┬───┐
│ 1 │ 2 │ 3 │
├───┼───┼───┤
│ 4 │ 5 │ 6 │
├───┼───┼───┤
│ 7 │ 8 │ 9 │
└───┴───┴───┘
```

## Cài đặt

Repo bao gồm sẵn model weights `models/best.pt` (~20 MB), không cần download thêm.

```bash
git clone https://github.com/hoahoa3197/captcha-detector.git
cd captcha-detector
pip install -e .
```

Hoặc cài trực tiếp từ git (không cần clone thủ công):

```bash
pip install git+https://github.com/hoahoa3197/captcha-detector.git
```

> ⚠️ **Cài trực tiếp qua pip không có `models/best.pt`.** Nếu bạn dùng cách này, hãy `git clone` repo và copy `models/best.pt` về cùng thư mục cha của package — hoặc set env var `CAPTCHA_DETECTOR_MODEL_PATH=/path/to/best.pt`.

### GPU (tuỳ chọn)

Mặc định `pip` cài torch CPU build. Nếu có NVIDIA GPU và muốn inference ~10× nhanh hơn, cài torch CUDA build trước:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

## Cách dùng

### Python API

```python
from captcha_detector import find_cells
from PIL import Image
from pathlib import Path

# Path string
find_cells("captcha.png", query="calculator")          # → [4, 5, 6]

# pathlib.Path
find_cells(Path("data/sample.jpg"), query="pencil")

# PIL Image (đã load)
find_cells(Image.open("captcha.png"), query="notebook", threshold=0.7)

# Threshold cao → ít ô khớp hơn nhưng confidence cao hơn
find_cells("captcha.png", query="scissors", threshold=0.85)
```

### Signature

```python
def find_cells(
    image: str | Path | PIL.Image.Image,
    query: str,
    threshold: float = 0.5,
) -> list[int]
```

| Param | Mô tả |
|---|---|
| `image` | Path string, `pathlib.Path`, hoặc `PIL.Image` của captcha 3×3 |
| `query` | Tên class — phải khớp class model đã train (xem dưới) |
| `threshold` | Confidence tối thiểu (inclusive `>=`). Default `0.5` |

**Returns:** `list[int]` — vị trí ô khớp (1–9, sorted). Empty nếu không có ô nào.

**Raises:**
- `ValueError` — `query` không có trong class list. Message kèm danh sách hợp lệ.
- `FileNotFoundError` — `models/best.pt` không tồn tại.

### Class list (model hiện tại)

```
calculator, notebook, pencil, scissors
```

Lấy programmatically:

```python
from captcha_detector.detector import _get_model
print(sorted(_get_model().names.values()))
```

## Performance

Đo trên RTX 4060 Ti 16 GB, Python 3.12, torch 2.5.1+cu121:

| Hardware | Latency / captcha (9 ô) | Throughput |
|---|---|---|
| RTX 4060 Ti (cuda:0) | ~10–15 ms | ~70 captcha/s |
| RTX 4060 Ti, lần đầu (load model) | ~1500 ms | (one-time) |
| CPU only (i7-12700) | ~120–180 ms | ~6 captcha/s |

## Lazy loading & singleton

Lần đầu gọi `find_cells()` mất ~1–2 s (load YOLO lên GPU). Các call sau dùng lại model đã cache → ~10–50 ms.

Force reload (vd sau khi swap model):

```python
from captcha_detector.detector import _get_model
_get_model.cache_clear()
```

## Error handling

```python
try:
    positions = find_cells("captcha.png", query="unicorn")
except ValueError as e:
    # "Class 'unicorn' not found in model. Available classes: [...]"
    ...
except FileNotFoundError as e:
    # "Model file not found at .../models/best.pt"
    ...
```

## Tests

```bash
pip install -e ".[test]"
pytest -v
```

14 tests cho splitter, config, và `find_cells` API (happy path, threshold, query không có, model thiếu, PIL/Path input).

## Cấu trúc repo

```
captcha-detector/
├── pyproject.toml
├── README.md
├── LICENSE
├── src/captcha_detector/
│   ├── __init__.py             ← re-export find_cells
│   ├── splitter.py             ← split_3x3()
│   ├── config.py               ← MODEL_PATH, DEVICE, threshold
│   └── detector.py             ← find_cells() + singleton model
├── models/best.pt              ← YOLO26 weights (~20 MB)
└── tests/
    ├── test_splitter.py
    ├── test_config.py
    └── test_detector.py
```

## License

MIT — xem [LICENSE](LICENSE).
