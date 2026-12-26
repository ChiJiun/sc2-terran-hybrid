"""CPU inference for the trained micro policy.

This lives under ``bot/`` rather than ``train/`` because it has to ship inside
the AI Arena zip, and ``train/`` is excluded from that archive -- it depends on
torch, which is several times the 50 MB size cap on its own. The only runtime
dependency here is ``onnxruntime``.

The export side of the pipeline is in ``train/export.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from bot.micro.actions import ACTION_DIM

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "policy.onnx"


class OnnxPolicy:
    """Greedy micro policy backed by an ONNX graph.

    Threading is pinned to a single thread on purpose. The ladder runs several
    bots concurrently on shared hardware, and letting onnxruntime spawn a thread
    per core measurably *hurts* latency for a batch this small while adding the
    risk of a step-time violation.
    """

    def __init__(self, path: str | Path, *, num_threads: int = 1):
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"policy not found: {self.path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        self._obs_name = inputs[0].name
        self._mask_name = inputs[1].name
        # What this model was trained on. New observations and actions are only
        # ever added at the end, so an older model reads the front of both.
        self.obs_dim = int(inputs[0].shape[1])
        self.action_dim = int(inputs[1].shape[1])

    def act(self, obs: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Greedy action ids for ``(n_units, OBS_DIM)`` observations.

        An empty army short-circuits without touching the session: "every unit
        died this step" is a common case that should not pay inference cost.
        """
        if obs.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        if mask is None:
            mask = np.ones((obs.shape[0], ACTION_DIM), dtype=bool)
        out = self.session.run(
            None,
            {
                self._obs_name: np.ascontiguousarray(obs[:, : self.obs_dim], dtype=np.float32),
                self._mask_name: np.ascontiguousarray(mask[:, : self.action_dim], dtype=bool),
            },
        )
        return out[0].astype(np.int64)

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


def try_load(path: str | Path | None = None) -> Optional[OnnxPolicy]:
    """Load the policy, or return ``None`` if it is unavailable.

    Used by the bot so that a missing or corrupt model degrades to scripted
    micro and still plays a full game, rather than crashing out and forfeiting.
    A forfeit teaches us nothing; a game played with the baseline still scores.
    """
    candidate = Path(path) if path else DEFAULT_MODEL_PATH
    try:
        return OnnxPolicy(candidate)
    except Exception:
        return None
