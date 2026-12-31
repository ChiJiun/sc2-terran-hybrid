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


def export_mlp_onnx(
    weights: dict,
    path: str | Path,
    *,
    metadata: dict,
    opset: int = ONNX_OPSET,
) -> Path:
    """Export a 2-layer tanh MLP (with optional linear skip ``w3``) to ONNX.

    Uses ``onnx.helper`` directly so export is instant, deterministic, warning-free,
    and embeds JSON ``metadata`` (feature names, head sizes, thresholds) in
    ``model.metadata_props``.
    """
    import json

    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    w1 = np.asarray(weights["w1"], dtype=np.float32)
    b1 = np.asarray(weights["b1"], dtype=np.float32)
    w2 = np.asarray(weights["w2"], dtype=np.float32)
    b2 = np.asarray(weights["b2"], dtype=np.float32)
    has_second = "w_out" in weights and weights["w_out"] is not None
    in_dim = int(w1.shape[0])
    out_dim = int(np.asarray(weights["w_out"]).shape[1]) if has_second else int(w2.shape[1])

    inits = [
        numpy_helper.from_array(w1, name="w1"),
        numpy_helper.from_array(b1, name="b1"),
        numpy_helper.from_array(w2, name="w2"),
        numpy_helper.from_array(b2, name="b2"),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "w1"], ["h1_mm"]),
        helper.make_node("Add", ["h1_mm", "b1"], ["h1_pre"]),
        helper.make_node("Tanh", ["h1_pre"], ["h1"]),
        helper.make_node("MatMul", ["h1", "w2"], ["h2_mm"]),
        helper.make_node("Add", ["h2_mm", "b2"], ["h2_pre" if has_second else "y_mlp"]),
    ]
    if has_second:
        w_out = np.asarray(weights["w_out"], dtype=np.float32)
        b_out = np.asarray(weights["b_out"], dtype=np.float32)
        inits.extend([
            numpy_helper.from_array(w_out, name="w_out"),
            numpy_helper.from_array(b_out, name="b_out"),
        ])
        nodes.extend([
            helper.make_node("Tanh", ["h2_pre"], ["h2"]),
            helper.make_node("MatMul", ["h2", "w_out"], ["y_mm"]),
            helper.make_node("Add", ["y_mm", "b_out"], ["y_mlp"]),
        ])

    if "w3" in weights and weights["w3"] is not None:
        w3 = np.asarray(weights["w3"], dtype=np.float32)
        inits.append(numpy_helper.from_array(w3, name="w3"))
        nodes.extend([
            helper.make_node("MatMul", ["x", "w3"], ["y_skip"]),
            helper.make_node("Add", ["y_mlp", "y_skip"], ["y"]),
        ])
        out_name = "y"
    else:
        out_name = "y_mlp"

    graph = helper.make_graph(
        nodes,
        "mlp_policy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", in_dim])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, ["batch", out_dim])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 9
    for key, val in metadata.items():
        prop = model.metadata_props.add()
        prop.key = str(key)
        prop.value = json.dumps(val, ensure_ascii=False)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def export_strategy(net, path: str | Path) -> Path:
    """Export a ``StrategyNet`` to ONNX and verify output matches NumPy."""
    import numpy as np

    from bot.macro.strategy import FEATURES, SIZES, StrategyNet

    out = export_mlp_onnx(
        net.weights,
        path,
        metadata={"features": list(FEATURES), "sizes": list(SIZES), "decides": bool(net.decides)},
    )
    loaded = StrategyNet.load(str(out))
    probe = np.linspace(0.0, 1.0, len(FEATURES), dtype=np.float32)
    masks = [np.ones(n, dtype=bool) for n in SIZES]
    for a, b in zip(net.probabilities(probe, masks), loaded.probabilities(probe, masks)):
        if not np.allclose(a, b, atol=1e-5):
            raise RuntimeError(f"ONNX strategy export mismatch for {out}")
    return out


def export_battle(net, path: str | Path) -> Path:
    """Export a ``BattleNet`` to ONNX and verify output matches NumPy."""
    import numpy as np

    from bot.tactics.battle import FEATURES, OPTIONS, BattleNet

    out = export_mlp_onnx(
        net.weights,
        path,
        metadata={"features": list(FEATURES), "options": list(OPTIONS)},
    )
    loaded = BattleNet.load(str(out))
    probe = np.linspace(0.0, 1.0, len(FEATURES), dtype=np.float32)
    if not np.allclose(net.worth(probe), loaded.worth(probe), atol=1e-5):
        raise RuntimeError(f"ONNX battle export mismatch for {out}")
    return out


def export_winrate(model, path: str | Path) -> Path:
    """Export a ``WinRate`` network to ONNX and verify output matches NumPy."""
    import numpy as np

    from bot.macro.strategy import FEATURES
    from bot.macro.winrate import WinRate

    out = export_mlp_onnx(
        model.weights,
        path,
        metadata={"features": list(FEATURES), "give_up_below": float(model.give_up_below)},
    )
    loaded = WinRate.load(str(out))
    probe = np.linspace(0.0, 1.0, len(FEATURES), dtype=np.float32)
    if not np.allclose(model.chance(probe), loaded.chance(probe), atol=1e-5):
        raise RuntimeError(f"ONNX winrate export mismatch for {out}")
    return out


def export_macro_tools(net, path: str | Path) -> Path:
    """Export a ``MacroToolNet`` to ONNX and verify output matches NumPy."""
    import numpy as np

    from bot.macro.tool_policy import ACTION_COUNT, TOOL_FEATURES, TOOL_NAMES, MacroToolNet

    out = export_mlp_onnx(
        net.weights,
        path,
        metadata={
            "features": list(TOOL_FEATURES),
            "tools": list(TOOL_NAMES),
            "uses_mask": bool(getattr(net, "uses_mask", False)),
        },
    )
    loaded = MacroToolNet.load(str(out))
    probe = np.linspace(0.0, 1.0, len(TOOL_FEATURES), dtype=np.float32)
    mask = np.ones(ACTION_COUNT, dtype=bool)
    if not np.allclose(net.probabilities(probe, mask), loaded.probabilities(probe, mask), atol=1e-5):
        raise RuntimeError(f"ONNX macro_tools export mismatch for {out}")
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export non-micro .npz models to .onnx")
    parser.add_argument("kind", choices=("strategy", "battle", "winrate", "macro_tools"))
    parser.add_argument("src", help="Source .npz model")
    parser.add_argument("dst", help="Destination .onnx path")
    args = parser.parse_args()

    if args.kind == "strategy":
        from bot.macro.strategy import StrategyNet

        export_strategy(StrategyNet.load(args.src), args.dst)
    elif args.kind == "battle":
        from bot.tactics.battle import BattleNet

        export_battle(BattleNet.load(args.src), args.dst)
    elif args.kind == "macro_tools":
        from bot.macro.tool_policy import MacroToolNet

        export_macro_tools(MacroToolNet.load(args.src), args.dst)
    else:
        from bot.macro.winrate import WinRate

        export_winrate(WinRate.load(args.src), args.dst)
    print(f"exported {args.kind} -> {args.dst}")
