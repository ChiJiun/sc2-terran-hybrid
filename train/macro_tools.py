"""Imitation training for the 1-2s macro tool picker, exporting directly to ONNX.

    MACRO_TOOLS_RECORD=tool_games/ python -m evaluation.arena run ...
    python -m train.macro_tools tool_games/ --out models/macro_tools.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bot.macro.tool_policy import ACTION_COUNT, TOOL_FEATURES, TOOL_NAMES, MacroToolNet
from train.export import export_macro_tools


def load_dataset(*folders: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, masks, acts = [], [], []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if tuple(data["features"]) != TOOL_FEATURES or tuple(data["tools"]) != TOOL_NAMES:
                    continue
                if len(data["actions"]) == 0:
                    continue
                xs.append(data["x"].astype(np.float32))
                masks.append(data["masks"].astype(bool))
                acts.append(data["actions"].astype(np.int64))
    if not xs:
        raise ValueError("no compatible macro-tool recordings found")
    return np.concatenate(xs), np.concatenate(masks), np.concatenate(acts)


def fit(
    x: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    *,
    init: MacroToolNet | None = None,
    epochs: int = 30,
    lr: float = 3e-3,
    batch_size: int = 512,
    seed: int = 0,
) -> tuple[MacroToolNet, dict[str, float]]:
    """Train ``MacroToolNet`` by masked cross-entropy imitation."""
    torch.manual_seed(seed)
    base = init if init is not None else MacroToolNet.fresh(seed=seed)
    w1 = nn.Parameter(torch.tensor(base.weights["w1"], dtype=torch.float32))
    b1 = nn.Parameter(torch.tensor(base.weights["b1"], dtype=torch.float32))
    w2 = nn.Parameter(torch.tensor(base.weights["w2"], dtype=torch.float32))
    b2 = nn.Parameter(torch.tensor(base.weights["b2"], dtype=torch.float32))
    w3 = nn.Parameter(torch.tensor(base.weights["w3"], dtype=torch.float32))
    params = [w1, b1, w2, b2, w3]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    tx = torch.tensor(x, dtype=torch.float32)
    tmask = torch.tensor(masks, dtype=torch.bool)
    tact = torch.tensor(actions, dtype=torch.long)

    n = len(actions)
    perm_rng = np.random.default_rng(seed)
    loss_val = 0.0
    for _ in range(epochs):
        order = perm_rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            bx, bm, ba = tx[idx], tmask[idx], tact[idx]
            logits = torch.tanh(bx @ w1 + b1) @ w2 + b2 + bx @ w3
            logits = logits.masked_fill(~bm, -1e9)
            loss = nn.functional.cross_entropy(logits, ba)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())

    with torch.no_grad():
        all_logits = torch.tanh(tx @ w1 + b1) @ w2 + b2 + tx @ w3
        all_logits = all_logits.masked_fill(~tmask, -1e9)
        preds = all_logits.argmax(dim=-1)
        agreement = float((preds == tact).float().mean().item())

    net = MacroToolNet({
        "w1": w1.detach().numpy(),
        "b1": b1.detach().numpy(),
        "w2": w2.detach().numpy(),
        "b2": b2.detach().numpy(),
        "w3": w3.detach().numpy(),
    })
    return net, {"rows": float(n), "loss": loss_val, "agreement": agreement}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train macro tool picker and export to ONNX")
    parser.add_argument("folders", nargs="+", help="Folders of recorded .npz macro-tool games")
    parser.add_argument("--out", required=True, help="Output .onnx (or .npz) path")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    x, masks, actions = load_dataset(*args.folders)
    net, report = fit(x, masks, actions, epochs=args.epochs, lr=args.lr)
    if args.out.lower().endswith(".onnx"):
        export_macro_tools(net, args.out)
    else:
        net.save(args.out)
    print(
        f"rows={int(report['rows'])} loss={report['loss']:.4f} "
        f"agreement={report['agreement']:.3f} -> {args.out}"
    )


if __name__ == "__main__":
    main()
