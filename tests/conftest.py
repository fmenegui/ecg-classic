"""Shared test setup: release the ONNX sessions after each test module.

ecgdig keeps one onnxruntime session per model path for the life of the process (fast for an
evaluation worker). In a test process that reads many models, the sessions and their memory
arenas (several hundred MB per trained network) piled up until a 7 GB machine killed the worker."""

import gc
import sys

import pytest


@pytest.fixture(autouse=True, scope="module")
def _release_onnx_sessions():
    yield
    for name in ("ecgdig.inkmodel", "ecgdig.pagemodel", "ecgdig.restoremodel", "ecgdig.dewarp", "ecgdig.gridmodel"):
        mod = sys.modules.get(name)
        for attr in ("_SESS", "_CACHE"):
            d = getattr(mod, attr, None) if mod is not None else None
            if isinstance(d, dict):
                d.clear()
    gc.collect()
