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


def load_games(*folders: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load recorded games including log_p, per-game outcome ``won``, and ``game_id``."""
    xs, masks, acts, log_ps, wons, gids = [], [], [], [], [], []
    gid = 0
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if tuple(data["features"]) != TOOL_FEATURES or tuple(data["tools"]) != TOOL_NAMES:
                    continue
                n = len(data["actions"])
                if n == 0:
                    continue
                xs.append(data["x"].astype(np.float32))
                masks.append(data["masks"].astype(bool))
                acts.append(data["actions"].astype(np.int64))
                lp = data["log_p"].astype(np.float32) if "log_p" in data else np.zeros(n, dtype=np.float32)
                log_ps.append(lp)
                wons.append(np.full(n, float(data["won"]), dtype=np.float32))
                gids.append(np.full(n, gid, dtype=np.int64))
                gid += 1
    if not xs:
        raise ValueError("no compatible macro-tool recordings found")
    return (
        np.concatenate(xs),
        np.concatenate(masks),
        np.concatenate(acts),
        np.concatenate(log_ps),
        np.concatenate(wons),
        np.concatenate(gids),
    )


def td_advantages(
    x: np.ndarray,
    won: np.ndarray,
    game_ids: np.ndarray,
    winrate_model,
    *,
    lam: float = 0.92,
) -> np.ndarray:
    """Potential-based TD(lambda) advantages using calibrated ``winrate.onnx`` as Critic.

    Each 1-2s decision is credited by the change in win probability
    ``V(s_{t+1}) - V(s_t)`` traced backward from the final game outcome,
    solving long-horizon credit assignment without waiting solely on terminal win/loss.
    """
    from bot.macro.strategy import FEATURES as STRAT_FEATURES

    v = winrate_model.chance(x[:, : len(STRAT_FEATURES)]).astype(np.float32)
    adv = np.zeros(len(won), dtype=np.float32)
    for gid in np.unique(game_ids):
        idx = np.flatnonzero(game_ids == gid)
        vg = v[idx]
        target = float(won[idx[0]])
        next_v = np.empty_like(vg)
        next_v[:-1] = vg[1:]
        next_v[-1] = target
        deltas = next_v - vg
        running = 0.0
        for k in range(len(idx) - 1, -1, -1):
            running = float(deltas[k]) + lam * running
            adv[idx[k]] = running
    return adv


def update(
    base: MacroToolNet,
    x: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    old_log_p: np.ndarray,
    won: np.ndarray,
    *,
    game_ids: np.ndarray | None = None,
    winrate_model=None,
    kl_beta: float = 0.05,
    epochs: int = 8,
    lr: float = 5e-4,
    clip: float = 0.15,
    max_kl: float = 0.05,
    batch_size: int = 1024,
    seed: int = 0,
) -> tuple[MacroToolNet, dict[str, float]]:
    """PPO-clipped advantage update with optional winrate-Critic TD(lambda) and AlphaStar KL anchor."""
    torch.manual_seed(seed)
    w1 = nn.Parameter(torch.tensor(base.weights["w1"], dtype=torch.float32))
    b1 = nn.Parameter(torch.tensor(base.weights["b1"], dtype=torch.float32))
    w2 = nn.Parameter(torch.tensor(base.weights["w2"], dtype=torch.float32))
    b2 = nn.Parameter(torch.tensor(base.weights["b2"], dtype=torch.float32))
    w3 = nn.Parameter(torch.tensor(base.weights["w3"], dtype=torch.float32))
    opt = torch.optim.Adam([w1, b1, w2, b2, w3], lr=lr, weight_decay=1e-4)

    tx = torch.tensor(x, dtype=torch.float32)
    tmask = torch.tensor(masks, dtype=torch.bool)
    tact = torch.tensor(actions, dtype=torch.long)
    told = torch.tensor(old_log_p, dtype=torch.float32)
    if winrate_model is not None and game_ids is not None:
        raw_adv = td_advantages(x, won, game_ids, winrate_model)
    else:
        raw_adv = won - float(won.mean())
    adv = torch.tensor(raw_adv, dtype=torch.float32)
    adv = adv / (adv.std() + 1e-6)

    with torch.no_grad():
        prior_logits = (torch.tanh(tx @ w1 + b1) @ w2 + b2 + tx @ w3).masked_fill(~tmask, -1e9)
        prior_log_probs = torch.log_softmax(prior_logits, dim=-1)
        prior_probs = prior_log_probs.exp()

    n = len(actions)
    rng = np.random.default_rng(seed)
    kl_val = 0.0
    ran_epochs = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            bx, bm, ba, bo, badv = tx[idx], tmask[idx], tact[idx], told[idx], adv[idx]
            logits = torch.tanh(bx @ w1 + b1) @ w2 + b2 + bx @ w3
            logits = logits.masked_fill(~bm, -1e9)
            log_probs = torch.log_softmax(logits, dim=-1)
            new_lp = log_probs.gather(1, ba.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(torch.clamp(new_lp - bo, -5.0, 5.0))
            surr1 = ratio * badv
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * badv
            ppo_loss = -torch.minimum(surr1, surr2).mean()
            kl_prior = (prior_probs[idx] * (prior_log_probs[idx] - log_probs)).masked_fill(~bm, 0.0).sum(dim=-1).mean()
            loss = ppo_loss + kl_beta * kl_prior
            opt.zero_grad()
            loss.backward()
            opt.step()
        ran_epochs += 1
        with torch.no_grad():
            all_logits = torch.tanh(tx @ w1 + b1) @ w2 + b2 + tx @ w3
            all_logits = all_logits.masked_fill(~tmask, -1e9)
            new_all = torch.log_softmax(all_logits, dim=-1).gather(1, tact.unsqueeze(1)).squeeze(1)
            kl_val = float((told - new_all).mean().abs().item())
            if kl_val > max_kl:
                break

    net = MacroToolNet({
        "w1": w1.detach().numpy(),
        "b1": b1.detach().numpy(),
        "w2": w2.detach().numpy(),
        "b2": b2.detach().numpy(),
        "w3": w3.detach().numpy(),
    })
    return net, {"rows": float(n), "won": float(won.mean()), "epochs": float(ran_epochs), "kl": kl_val}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train macro tool picker and export to ONNX")
    parser.add_argument("folders", nargs="+", help="Folders of recorded .npz macro-tool games")
    parser.add_argument("--out", required=True, help="Output .onnx (or .npz) path")
    parser.add_argument("--save-npz", help="Optional .npz checkpoint path for continued RL updates")
    parser.add_argument("--rl-from", help="Starting .npz checkpoint for PPO-clipped RL update")
    parser.add_argument("--winrate-critic", help="Optional calibrated winrate.onnx for TD(lambda) advantages")
    parser.add_argument("--kl-beta", type=float, default=0.05, help="AlphaStar-style KL anchor weight to prior")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    if args.rl_from:
        base = MacroToolNet.load(args.rl_from)
        x, masks, actions, log_p, won, game_ids = load_games(*args.folders)
        critic = None
        if args.winrate_critic:
            from bot.macro.winrate import WinRate
            critic = WinRate.load(args.winrate_critic)
        net, report = update(
            base, x, masks, actions, log_p, won,
            game_ids=game_ids, winrate_model=critic, kl_beta=args.kl_beta,
            epochs=args.epochs, lr=args.lr,
        )
        if args.save_npz:
            net.save(args.save_npz)
        if args.out.lower().endswith(".onnx"):
            export_macro_tools(net, args.out)
        else:
            net.save(args.out)
        print(
            f"rl rows={int(report['rows'])} won={report['won']:.3f} "
            f"epochs={int(report['epochs'])} kl={report['kl']:.4f} -> {args.out}"
        )
        return

    x, masks, actions = load_dataset(*args.folders)
    net, report = fit(x, masks, actions, epochs=args.epochs, lr=args.lr)
    if args.save_npz:
        net.save(args.save_npz)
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
