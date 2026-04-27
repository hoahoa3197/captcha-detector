from pathlib import Path
from importlib import reload


def test_config_defaults(monkeypatch):
    monkeypatch.delenv("CAPTCHA_DETECTOR_MODEL_PATH", raising=False)
    from captcha_detector import config
    reload(config)

    assert (config.ROOT / "src" / "captcha_detector").is_dir()
    assert config.MODEL_PATH == config.DEFAULT_MODEL_PATH
    assert config.DEFAULT_MODEL_PATH == config.ROOT / "models" / "best.pt"
    assert config.DEVICE in ("cuda:0", "cpu")
    assert config.DEFAULT_CONFIDENCE_THRESHOLD == 0.5
    assert config.GRID_SIZE == 3
    assert config.IMG_SIZE == 224


def test_config_env_override(tmp_path: Path, monkeypatch):
    custom = tmp_path / "custom_best.pt"
    monkeypatch.setenv("CAPTCHA_DETECTOR_MODEL_PATH", str(custom))
    from captcha_detector import config
    reload(config)
    assert config.MODEL_PATH == custom
