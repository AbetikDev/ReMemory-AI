"""Pytest fixtures for isolated ReMemory AI integration and acceptance tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import load_settings
from api.main import create_app


@pytest.fixture()
def temp_settings(tmp_path: Path):
    return load_settings(data_dir_override=tmp_path / "data")


@pytest.fixture()
def client(temp_settings):
    app = create_app(temp_settings)
    with TestClient(app) as tc:
        yield tc
