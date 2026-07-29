"""Phase 1 Exit Gate: config validation raises on a corrupted YAML."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_engine.config.loader import (
    CONFIG_PATH_ENV,
    ConfigError,
    RagSettings,
    load_settings,
)


def test_default_config_loads_and_validates():
    s = load_settings()
    assert isinstance(s, RagSettings)
    assert s.version
    assert s.retrieval.top_k > s.retrieval.top_n
    # README §0.6: offline profile must never enable Pinecone.
    assert s.vector_store.pinecone.enabled is False


def test_missing_file_raises_config_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_settings(tmp_path / "does-not-exist.yaml")


def test_malformed_yaml_raises_config_error(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: '1.0.0'\nretrieval: {top_k: 12,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="malformed"):
        load_settings(bad)


def test_yaml_not_a_mapping_raises(tmp_path: Path):
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_settings(bad)


def test_missing_required_field_raises(tmp_path: Path):
    bad = tmp_path / "partial.yaml"
    bad.write_text("version: '1.0.0'\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="failed validation"):
        load_settings(bad)


def test_invalid_similarity_threshold_raises(tmp_path: Path, monkeypatch):
    good = load_settings()
    data = good.model_dump()
    data["retrieval"]["similarity_threshold"] = 1.5  # out of [0,1]
    import yaml

    bad = tmp_path / "oob.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="failed validation"):
        load_settings(bad)


def test_namespace_pattern_requires_placeholders(tmp_path: Path):
    good = load_settings()
    data = good.model_dump()
    data["namespace"]["pattern"] = "static_namespace"  # missing {grade}/{subject}
    import yaml

    bad = tmp_path / "np.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="failed validation"):
        load_settings(bad)


def test_env_var_overrides_path(tmp_path: Path, monkeypatch):
    good = load_settings()
    import yaml

    alt = tmp_path / "alt.yaml"
    alt.write_text(yaml.safe_dump(good.model_dump()), encoding="utf-8")
    monkeypatch.setenv(CONFIG_PATH_ENV, str(alt))
    s = load_settings()
    assert s.version == good.version
