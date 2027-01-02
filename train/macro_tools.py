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

from bot.macro.backfill import backfill_strategy_features
from bot.macro.strategy import FEATURES as BASE_FEATURES
from bot.macro.tool_policy import ACTION_COUNT, TOOL_FEATURES, TOOL_NAMES, MacroToolNet
from train.export import export_macro_tools


def _align_tool_recording(data, *, kmeans_bundle: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Align & backfill an older macro-tool recording to current ``TOOL_FEATURES`` and ``TOOL_NAMES``."""
    rec_tools = tuple(str(t) for t in data["tools"])
    if rec_tools != TOOL_NAMES[: len(rec_tools)]:
        return None
    rec_feats = tuple(str(f) for f in data["features"])
    if "box_minerals" not in rec_feats:
        return None
    n = len(data["actions"])
    if n == 0:
        return None
    box_start = rec_feats.index("box_minerals")
    base_rec = rec_feats[:box_start]
    raw_x = data["x"].astype(np.float32)
    base_x = backfill_strategy_features(raw_x[:, :box_start], base_rec, kmeans_bundle=kmeans_bundle)
    rec_map = {name: i for i, name in enumerate(rec_feats)}
    tail_names = TOOL_FEATURES[len(BASE_FEATURES) :]
    tail_cols = np.zeros((n, len(tail_names)), dtype=np.float32)
    for j, tname in enumerate(tail_names):
        idx = rec_map.get(tname)
        if idx is not None:
            tail_cols[:, j] = raw_x[:, idx]

    actions_arr = data["actions"].astype(np.int64)
    # Reconstruct LoopedWSP working-memory registers (picked_<TOOL>) on older recordings
    first_picked_name = f"picked_{TOOL_NAMES[1]}"
    if first_picked_name in tail_names and first_picked_name not in rec_map:
        p_start = tail_names.index(first_picked_name)
        n_tools = len(TOOL_NAMES) - 1
        picks_idx = rec_map.get("picks_so_far")
        picks_k = (
            np.round(raw_x[:, picks_idx] * 8.0).astype(np.int64)
            if picks_idx is not None
            else np.zeros(n, dtype=np.int64)
        )
        running = np.zeros(n_tools, dtype=np.float32)
        for i in range(n):
            if picks_k[i] == 0:
                running[:] = 0.0
            tail_cols[i, p_start : p_start + n_tools] = np.minimum(running, 3.0)
            act = int(actions_arr[i])
            if 1 <= act <= n_tools:
                running[act - 1] += 1.0

    x_out = np.hstack([base_x, tail_cols]).astype(np.float32)
    masks = data["masks"].astype(bool)
    if len(rec_tools) < len(TOOL_NAMES):
        masks = np.hstack([masks, np.zeros((n, len(TOOL_NAMES) - len(rec_tools)), dtype=bool)])
    return x_out, masks, actions_arr


def load_dataset(*folders: str, kmeans_bundle: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, masks, acts = [], [], []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if not {"x", "masks", "actions", "tools", "features"} <= set(data.files):
                    continue
                aligned = _align_tool_recording(data, kmeans_bundle=kmeans_bundle)
                if aligned is None:
                    continue
                xs.append(aligned[0])
                masks.append(aligned[1])
                acts.append(aligned[2])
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


def fit_awr(
    x: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    won: np.ndarray,
    game_ids: np.ndarray,
    winrate_model,
    *,
    init: MacroToolNet | None = None,
    hidden: int = 384,
    hidden2: int = 192,
    use_mask: bool = True,
    advice_dropout: float = 0.60,
    advice_dropout_end: float = 1.00,
    advice_l2: float = 4e-3,
    tau: float = 0.45,
    epochs: int = 45,
    lr: float = 3.5e-3,
    batch_size: int = 1024,
    seed: int = 0,
) -> tuple[MacroToolNet, dict[str, float]]:
    """Diff-LoopedWSP + Advantage-Weighted Regression (AWR) with Progressive Advice Dropout.

    Starts from closed-form LoopedWSP weight-space registers (``MacroToolNet.wsp``),
    feeds the legal-tool mask alongside raw state + ``picked_*`` registers into a
    2-hidden-layer residual MLP, and progressively increases ``advice_*`` masking
    from ``advice_dropout`` up to ``advice_dropout_end`` with cosine LR decay so
    the network internalizes >=95% autonomous macro decision-making.
    """
    torch.manual_seed(seed)
    base = (
        init
        if init is not None
        else MacroToolNet.wsp(seed=seed, hidden=hidden, hidden2=hidden2, use_mask=use_mask)
    )
    uses_mask = bool(getattr(base, "uses_mask", False))
    has_second = "w_out" in base.weights
    w1 = nn.Parameter(torch.tensor(base.weights["w1"], dtype=torch.float32))
    b1 = nn.Parameter(torch.tensor(base.weights["b1"], dtype=torch.float32))
    w2 = nn.Parameter(torch.tensor(base.weights["w2"], dtype=torch.float32))
    b2 = nn.Parameter(torch.tensor(base.weights["b2"], dtype=torch.float32))
    w_out = nn.Parameter(torch.tensor(base.weights["w_out"], dtype=torch.float32)) if has_second else None
    b_out = nn.Parameter(torch.tensor(base.weights["b_out"], dtype=torch.float32)) if has_second else None
    w3 = nn.Parameter(torch.tensor(base.weights["w3"], dtype=torch.float32))
    mlp_params = [w1, b1, w2, b2] + ([w_out, b_out] if has_second else [])
    opt = torch.optim.Adam(
        [
            {"params": mlp_params, "weight_decay": 1e-5},
            {"params": [w3], "weight_decay": 0.0},
        ],
        lr=lr,
    )

    adv_start = TOOL_FEATURES.index(f"advice_{TOOL_NAMES[0]}")
    adv_end = adv_start + ACTION_COUNT

    raw_adv = td_advantages(x, won, game_ids, winrate_model)
    norm_adv = (raw_adv - float(raw_adv.mean())) / (float(raw_adv.std()) + 1e-6)
    # Blend TD(lambda) advantage with game outcome AND mild inverse-frequency class balancing
    # so rare critical tech tools (BUILD_FACTORY 0.13%, BUILD_STARPORT 0.07%, TRAIN_MEDIVAC 0.19%)
    # are never drowned out by STOP (81% of rows).
    counts = np.bincount(actions, minlength=ACTION_COUNT).astype(np.float32)
    freq_w = np.where(counts > 0.0, (float(len(actions)) / np.maximum(counts, 1.0)) ** 0.35, 1.0)
    class_w = np.clip(freq_w, 0.5, 12.0).astype(np.float32)
    sample_w = np.clip(np.exp(norm_adv / max(0.1, tau)) * (0.6 + 0.8 * won), 0.2, 3.0).astype(np.float32)
    sample_w = sample_w * class_w[actions]
    sample_w = sample_w / float(sample_w.mean())

    tx = torch.tensor(x, dtype=torch.float32)
    tmask = torch.tensor(masks, dtype=torch.bool)
    tact = torch.tensor(actions, dtype=torch.long)
    tw = torch.tensor(sample_w, dtype=torch.float32)

    def _forward(bx: torch.Tensor, bm: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([bx, bm.float()], dim=-1) if uses_mask else bx
        h = torch.tanh(inp @ w1 + b1)
        if has_second:
            h = torch.tanh(h @ w2 + b2)
            out = h @ w_out + b_out
        else:
            out = h @ w2 + b2
        return (out + inp @ w3).masked_fill(~bm, -1e9)

    n = len(actions)
    perm_rng = np.random.default_rng(seed)
    loss_val = 0.0
    for epoch in range(epochs):
        progress = epoch / max(1, epochs - 1)
        cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * progress))))
        for group in opt.param_groups:
            group["lr"] = cur_lr
        cur_drop = advice_dropout + (max(advice_dropout, advice_dropout_end) - advice_dropout) * progress
        order = perm_rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            bx, bm, ba, bw = tx[idx], tmask[idx], tact[idx], tw[idx]
            if cur_drop > 0.0:
                bx = bx.clone()
                drop = torch.rand(len(bx)) < cur_drop
                bx[drop, adv_start:adv_end] = 0.0
            logits = _forward(bx, bm)
            ce = nn.functional.cross_entropy(logits, ba, reduction="none")
            adv_pen = advice_l2 * (w3[adv_start:adv_end] ** 2).mean()
            loss = (ce * bw).mean() + adv_pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())

    with torch.no_grad():
        all_logits = _forward(tx, tmask)
        agreement = float((all_logits.argmax(dim=-1) == tact).float().mean().item())
        tx_auto = tx.clone()
        tx_auto[:, adv_start:adv_end] = 0.0
        auto_logits = _forward(tx_auto, tmask)
        autonomous = float((auto_logits.argmax(dim=-1) == tact).float().mean().item())

    weights = {
        "w1": w1.detach().numpy(),
        "b1": b1.detach().numpy(),
        "w2": w2.detach().numpy(),
        "b2": b2.detach().numpy(),
        "w3": w3.detach().numpy(),
    }
    if has_second:
        weights["w_out"] = w_out.detach().numpy()
        weights["b_out"] = b_out.detach().numpy()
    net = MacroToolNet(weights, uses_mask=uses_mask)
    return net, {
        "rows": float(n),
        "games": float(len(np.unique(game_ids))),
        "loss": loss_val,
        "agreement": agreement,
        "autonomous_no_advice": autonomous,
    }


def load_games(*folders: str, kmeans_bundle: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load recorded games including log_p, per-game outcome ``won``, and ``game_id``."""
    xs, masks, acts, log_ps, wons, gids = [], [], [], [], [], []
    gid = 0
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if not {"x", "masks", "actions", "tools", "features", "won"} <= set(data.files):
                    continue
                aligned = _align_tool_recording(data, kmeans_bundle=kmeans_bundle)
                if aligned is None:
                    continue
                x_out, m_out, a_out = aligned
                n = len(a_out)
                xs.append(x_out)
                masks.append(m_out)
                acts.append(a_out)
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
    """PPO-clipped advantage update with optional winrate-Critic TD(lambda) and AlphaStar KL anchor.
    Supports both 1-hidden-layer and 2-hidden-layer (``w_out``/``b_out``) + ``uses_mask`` Diff-LoopedWSP nets,
    automatically lifting older checkpoints when ``TOOL_FEATURES`` gains trailing columns."""
    torch.manual_seed(seed)
    uses_mask = bool(getattr(base, "uses_mask", False))
    w1_np = np.array(base.weights["w1"], dtype=np.float32)
    b1_np = np.array(base.weights["b1"], dtype=np.float32)
    w2_np = np.array(base.weights["w2"], dtype=np.float32)
    b2_np = np.array(base.weights["b2"], dtype=np.float32)
    w3_np = np.array(base.weights["w3"], dtype=np.float32)
    has_two = "w_out" in base.weights
    w_out_np = np.array(base.weights["w_out"], dtype=np.float32) if has_two else None
    b_out_np = np.array(base.weights["b_out"], dtype=np.float32) if has_two else None

    cur_feat_dim = int(x.shape[1])
    cur_action_dim = int(masks.shape[1])
    old_action_dim = int(w3_np.shape[1])
    old_mask_dim = old_action_dim if uses_mask else 0
    new_mask_dim = cur_action_dim if uses_mask else 0
    base_feat_dim = int(w1_np.shape[0]) - old_mask_dim
    col_map = getattr(base, "_col_map", None)
    tool_map = getattr(base, "_tool_map", None)

    if (
        col_map is not None
        or tool_map is not None
        or cur_feat_dim != base_feat_dim
        or cur_action_dim != old_action_dim
    ):
        cm = (
            np.asarray(col_map, dtype=np.int64)
            if col_map is not None
            else np.arange(min(base_feat_dim, cur_feat_dim), dtype=np.int64)
        )
        tm = (
            np.asarray(tool_map, dtype=np.int64)
            if tool_map is not None
            else np.arange(min(old_action_dim, cur_action_dim), dtype=np.int64)
        )
        new_w1 = np.zeros((cur_feat_dim + new_mask_dim, w1_np.shape[1]), dtype=np.float32)
        new_w1[cm] = w1_np[: len(cm)]
        if uses_mask:
            new_w1[cur_feat_dim + tm] = w1_np[base_feat_dim : base_feat_dim + len(tm)]
        new_w3 = np.zeros((cur_feat_dim + new_mask_dim, cur_action_dim), dtype=np.float32)
        new_w3[np.ix_(cm, tm)] = w3_np[: len(cm), : len(tm)]
        if uses_mask:
            new_w3[np.ix_(cur_feat_dim + tm, tm)] = w3_np[
                base_feat_dim : base_feat_dim + len(tm), : len(tm)
            ]
        w1_np, w3_np = new_w1, new_w3
        if tool_map is not None or cur_action_dim != old_action_dim:
            if has_two:
                new_w_out = np.zeros((w_out_np.shape[0], cur_action_dim), dtype=np.float32)
                new_w_out[:, tm] = w_out_np[:, : len(tm)]
                new_b_out = np.zeros((cur_action_dim,), dtype=np.float32)
                new_b_out[tm] = b_out_np[: len(tm)]
                w_out_np, b_out_np = new_w_out, new_b_out
            else:
                new_w2 = np.zeros((w2_np.shape[0], cur_action_dim), dtype=np.float32)
                new_w2[:, tm] = w2_np[:, : len(tm)]
                new_b2 = np.zeros((cur_action_dim,), dtype=np.float32)
                new_b2[tm] = b2_np[: len(tm)]
                w2_np, b2_np = new_w2, new_b2

    w1 = nn.Parameter(torch.tensor(w1_np, dtype=torch.float32))
    b1 = nn.Parameter(torch.tensor(b1_np, dtype=torch.float32))
    w2 = nn.Parameter(torch.tensor(w2_np, dtype=torch.float32))
    b2 = nn.Parameter(torch.tensor(b2_np, dtype=torch.float32))
    w3 = nn.Parameter(torch.tensor(w3_np, dtype=torch.float32))
    if has_two:
        w_out = nn.Parameter(torch.tensor(w_out_np, dtype=torch.float32))
        b_out = nn.Parameter(torch.tensor(b_out_np, dtype=torch.float32))
        params = [w1, b1, w2, b2, w_out, b_out, w3]
    else:
        w_out = b_out = None
        params = [w1, b1, w2, b2, w3]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    x_in = np.concatenate([x, masks.astype(np.float32)], axis=1) if uses_mask else x
    expected_in = int(w1.shape[0])
    if x_in.shape[1] > expected_in:
        x_in = x_in[:, :expected_in]
    elif x_in.shape[1] < expected_in:
        pad = np.zeros((x_in.shape[0], expected_in - x_in.shape[1]), dtype=np.float32)
        x_in = np.concatenate([x_in, pad], axis=1)

    tx = torch.tensor(x_in, dtype=torch.float32)
    tmask = torch.tensor(masks, dtype=torch.bool)
    tact = torch.tensor(actions, dtype=torch.long)
    told = torch.tensor(old_log_p, dtype=torch.float32)
    if winrate_model is not None and game_ids is not None:
        raw_adv = td_advantages(x, won, game_ids, winrate_model)
    else:
        raw_adv = won - float(won.mean())
    adv = torch.tensor(raw_adv, dtype=torch.float32)
    adv = adv / (adv.std() + 1e-6)

    def _forward(bx: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(bx @ w1 + b1)
        if has_two:
            h2 = torch.tanh(h1 @ w2 + b2)
            return h2 @ w_out + b_out + bx @ w3
        return h1 @ w2 + b2 + bx @ w3

    with torch.no_grad():
        prior_logits = _forward(tx).masked_fill(~tmask, -1e9)
        prior_log_probs = torch.log_softmax(prior_logits, dim=-1)
        prior_probs = prior_log_probs.exp()
        prior_act_lp = prior_log_probs.gather(1, tact.unsqueeze(1)).squeeze(1)

    n = len(actions)
    rng = np.random.default_rng(seed)
    kl_val = 0.0
    ran_epochs = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            bx, bm, ba, badv = tx[idx], tmask[idx], tact[idx], adv[idx]
            bprior_lp = prior_act_lp[idx]
            logits = _forward(bx).masked_fill(~bm, -1e9)
            log_probs = torch.log_softmax(logits, dim=-1)
            new_lp = log_probs.gather(1, ba.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(torch.clamp(new_lp - bprior_lp, -5.0, 5.0))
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
            all_logits = _forward(tx).masked_fill(~tmask, -1e9)
            all_log_probs = torch.log_softmax(all_logits, dim=-1)
            kl_val = float(
                (prior_probs * (prior_log_probs - all_log_probs))
                .masked_fill(~tmask, 0.0)
                .sum(dim=-1)
                .mean()
                .item()
            )
            if kl_val > max_kl:
                break

    out_weights = {
        "w1": w1.detach().numpy(),
        "b1": b1.detach().numpy(),
        "w2": w2.detach().numpy(),
        "b2": b2.detach().numpy(),
        "w3": w3.detach().numpy(),
    }
    if has_two:
        out_weights["w_out"] = w_out.detach().numpy()
        out_weights["b_out"] = b_out.detach().numpy()
    net = MacroToolNet(
        out_weights,
        uses_mask=bool(getattr(base, "uses_mask", False)),
    )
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
