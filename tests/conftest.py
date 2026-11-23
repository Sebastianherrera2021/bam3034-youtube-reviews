"""Offline tests use the VADER baseline, so they run without the XLM-T download."""
import importlib

import pytest

import pipeline


@pytest.fixture(autouse=True)
def _offline_model(monkeypatch):
    monkeypatch.setattr(pipeline, "active_model", lambda: importlib.import_module("src.baseline"))
