import pytest

from moderation.config import _validate, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["routing"]["low_cutoff"] < cfg["routing"]["high_cutoff"]
    assert cfg["llm"]["max_retries"] == 2


def test_bad_cutoffs_rejected():
    cfg = load_config()
    cfg["routing"]["low_cutoff"] = 0.95
    with pytest.raises(ValueError):
        _validate(cfg)


def test_backoff_must_cover_retries():
    cfg = load_config()
    cfg["llm"]["backoff_seconds"] = [1]
    with pytest.raises(ValueError):
        _validate(cfg)
