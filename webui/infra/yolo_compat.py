# -*- coding: utf-8 -*-
"""Ultralytics compatibility for local OpenVINO XML weights.

Ultralytics accepts ``YOLO("best.xml")`` but its backend selector only
recognizes directories ending in ``_openvino_model`` during the first
``predict()``. The resource layout keeps weights directly beside model.json,
so teach the backend selector to recognize ``best.xml`` plus ``best.bin``.
"""
from __future__ import annotations

from pathlib import Path

_FLAG = "_timesaver_openvino_xml_patched"


def is_openvino_xml(path):
    """Return True when path is XML IR weights with a sibling .bin file."""
    candidate = Path(str(path))
    return (candidate.suffix.lower() == ".xml"
            and candidate.with_suffix(".bin").is_file())


def enable_xml_openvino_support():
    """Let Ultralytics load XML IR files without an ``*_openvino_model`` folder."""
    from ultralytics.nn.autobackend import AutoBackend

    if getattr(AutoBackend, _FLAG, False):
        return AutoBackend
    descriptor = AutoBackend.__dict__.get("_model_type")
    if descriptor is None:
        return AutoBackend
    original = getattr(descriptor, "__func__", descriptor)

    def model_type(path, dnn=False):
        if is_openvino_xml(path):
            return "openvino"
        return original(path, dnn)

    AutoBackend._model_type = staticmethod(model_type)
    setattr(AutoBackend, _FLAG, True)
    return AutoBackend
