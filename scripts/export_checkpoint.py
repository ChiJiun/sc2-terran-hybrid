#!/usr/bin/env python3
"""Export a specific training checkpoint to the deployable ONNX policy.

``train_micro`` overwrites ``models/policy.onnx`` on every save, so the file on
disk is always the *newest* policy -- which after a stage the agent could not
win is also the *worst* one. This script lets you pick the checkpoint you
actually want to ship (typically the one saved when a stage was cleared) and
checks that the export reproduces the PyTorch actor's decisions before it
replaces anything.

    python scripts/export_checkpoint.py ~/sc2/checkpoints/ckpt_001085550.pt
    python scripts/export_checkpoint.py CKPT --out models/policy.onnx

Needs torch, so run it from the training environment (WSL venv / Colab), not
from the ladder bot's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint", help="path to a ckpt_*.pt written by train_micro")
    p.add_argument("--out", default="models/policy.onnx", help="ONNX path to write")
    p.add_argument("--parity-samples", type=int, default=512,
                   help="random observations to compare PyTorch vs ONNX on")
    args = p.parse_args(argv)

    import numpy as np
    import torch

    from bot.micro.actions import ACTION_DIM
    from bot.micro.encoder import OBS_DIM
    from bot.micro.rl_policy import OnnxPolicy
    from train.export import export_actor
    from train.mappo import MAPPO
    from train.scenarios import CURRICULUM

    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        print(f"error: no such checkpoint: {ckpt}", file=sys.stderr)
        return 2

    agent = MAPPO.from_checkpoint(ckpt, device="cpu")
    extra = torch.load(ckpt, map_location="cpu", weights_only=False).get("extra", {})
    cur = extra.get("curriculum", {})
    stage_idx = int(cur.get("index", -1))
    stage_name = CURRICULUM[stage_idx].name if 0 <= stage_idx < len(CURRICULUM) else "?"
    results = cur.get("results", [])
    recent = results[-50:]
    win = f"{sum(recent) / len(recent):.0%} over last {len(recent)}" if recent else "n/a (stage just began)"

    print(f"checkpoint : {ckpt.name}")
    print(f"step       : {agent.state.global_step:,}")
    print(f"episodes   : {agent.state.episodes:,}")
    print(f"stage      : {stage_idx} ({stage_name}), episodes_in_stage={cur.get('episodes_in_stage', '?')}")
    print(f"win rate   : {win}")
    print(f"entropy_coef trained with: {agent.cfg.entropy_coef}")

    # Export to a temp path first; the live model is replaced only after parity holds.
    out = Path(args.out)
    tmp = out.with_suffix(".onnx.tmp")
    export_actor(agent.actor, tmp)

    rng = np.random.default_rng(0)
    obs = rng.uniform(-1.0, 1.0, size=(args.parity_samples, OBS_DIM)).astype(np.float32)
    mask = rng.random((args.parity_samples, ACTION_DIM)) > 0.3
    mask[:, 0] = True  # movement is always legal; a fully-false row is undefined
    onnx_policy = OnnxPolicy(str(tmp))
    onnx_actions = np.asarray(onnx_policy.act(obs, mask))
    with torch.no_grad():
        torch_actions = agent.select_actions(obs, mask, deterministic=True)[0]
    agree = float(np.mean(onnx_actions == torch_actions))
    print(f"parity     : {agree:.1%} of {args.parity_samples} greedy actions match PyTorch")

    if agree < 0.99:
        tmp.unlink(missing_ok=True)
        print("error: ONNX export disagrees with the PyTorch actor; nothing written", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.replace(out)
    print(f"wrote      : {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
