"""Shared CPU ONNX runner for non-micro decision layers (strategy, battle, winrate, macro tools).

Lives under ``bot/`` so the AI Arena submission zip only needs ``onnxruntime`` and
``numpy`` -- never ``torch`` or ``onnx``. Metadata (feature names, head sizes,
thresholds) travels inside ONNX ``custom_metadata_map`` as JSON strings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class OnnxModel:
    """Single-threaded CPU wrapper around an ONNX graph with JSON metadata."""

    def __init__(self, path: str | Path, *, num_threads: int = 1):
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"model not found: {self.path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        self.in_dim = int(inp.shape[1])
        self.out_dim = int(out.shape[1])
        self._raw_meta: dict[str, str] = dict(self.session.get_modelmeta().custom_metadata_map)

    def meta(self, key: str, default: Any = None) -> Any:
        if key not in self._raw_meta:
            return default
        return json.loads(self._raw_meta[key])

    def run(self, x: np.ndarray) -> np.ndarray:
        """Evaluate ``x`` of shape ``(F,)`` or ``(B, F)``.

        New features are only ever appended at the end, so an older model with
        fewer inputs reads the leading ``in_dim`` columns.
        """
        arr = np.asarray(x, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[np.newaxis, :]
        if arr.shape[1] < self.in_dim:
            raise ValueError(f"{self.path} expects {self.in_dim} features, got {arr.shape[1]}")
        batch = np.ascontiguousarray(arr[:, : self.in_dim], dtype=np.float32)
        out = self.session.run([self._output_name], {self._input_name: batch})[0]
        return out[0] if single else out
