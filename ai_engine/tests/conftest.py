"""Shared test fixtures."""

from __future__ import annotations

import pytest

from ai_engine.config.loader import get_settings
from ai_engine.core import context_engine as ce_module


@pytest.fixture(autouse=True)
def _reset_config_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_engine_singleton():
    ce_module.reset_engine_for_tests(None)
    yield
    ce_module.reset_engine_for_tests(None)
