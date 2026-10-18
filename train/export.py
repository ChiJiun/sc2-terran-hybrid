"""Export a trained actor to ONNX.

Why ONNX rather than shipping the PyTorch checkpoint
----------------------------------------------------
torch is roughly 200 MB installed; the AI Arena submission zip is capped at
50 MB. onnxruntime is an order of magnitude smaller and starts far faster,
which matters because the ladder gives each bot a bounded startup window. The
bot therefore depends on ``onnxruntime`` only, and never imports torch.

The export deliberately fixes nothing but the feature width: the batch axis is
dynamic because the number of units alive changes every step.

The *inference* half of this pipeline lives in ``bot/micro/rl_policy.py``, not
here -- it has to ship inside the submission zip, and ``train/`` does not.
"""

from __future__ import annotations

from pathlib import Path

from bot.micro.actions import ACTION_DIM
from bot.micro.encoder import OBS_DIM

# Re-exported for convenience so training scripts can round-trip a model without
# reaching across packages. The canonical definition is in bot/, which is what
# actually gets deployed.
from bot.micro.rl_policy import OnnxPolicy  # noqa: F401

ONNX_OPSET = 17
INPUT_OBS = "obs"
INPUT_MASK = "mask"
OUTPUT_ACTION = "action"


def export_actor(
    actor,
    path: str | Path,
    *,
    obs_dim: int = OBS_DIM,
    action_dim: int = ACTION_DIM,
    opset: int = ONNX_OPSET,
) -> Path:
    """Write ``actor`` to ``path`` as ONNX with a dynamic batch axis.

    Imports torch lazily so this module stays importable inside the ladder bot,
    where torch is absent.

    Exporter choice
    ---------------
    torch 2.5+ defaults to the dynamo exporter, which on this graph fails inside
    its own ``InlinePass`` and in any case does not accept ``dynamic_axes``. The
    TorchScript exporter handles a plain MLP with a dynamic batch dimension
    reliably, so we ask for it explicitly when the running torch offers the
    choice, and fall back to the default on older versions that only have one
    exporter. Pinning this here means a torch upgrade on Colab cannot silently
    change the shape of the deployed artifact.
    """
    import inspect

    import torch

    from train.networks import PolicyForExport

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = PolicyForExport(actor).eval()
    # Two rows, not one: exporting with batch size 1 lets a latent squeeze of the
    # batch axis go unnoticed until it breaks at runtime with a real army.
    dummy_obs = torch.zeros(2, obs_dim, dtype=torch.float32)
    dummy_mask = torch.ones(2, action_dim, dtype=torch.bool)

    kwargs = dict(
        input_names=[INPUT_OBS, INPUT_MASK],
        output_names=[OUTPUT_ACTION],
        dynamic_axes={
            INPUT_OBS: {0: "units"},
            INPUT_MASK: {0: "units"},
            OUTPUT_ACTION: {0: "units"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_obs, dummy_mask), str(path), **kwargs)
    return path
