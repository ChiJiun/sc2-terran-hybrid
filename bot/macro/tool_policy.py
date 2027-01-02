"""High-frequency macro tool picker (every 1-2s): picks the next tool from ``Toolbox``.

Pure logic, no ``sc2``. Rather than letting rules hard-code the build priority,
this layer lets a neural network (exported to ``.onnx``) pick actions one by one
from the currently legal ``TOOLS`` in ``bot/macro/tools.py``, stopping when it
chooses ``STOP`` or reaches ``MAX_PICKS_PER_STEP``.

The rule planner's suggested next tool is passed as an input feature (advice),
matching the project's handoff principle: rules advise, the model decides.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import numpy as np

from bot.macro.build_order import STANCES, Intent, MacroState
from bot.macro.strategy import FEATURES as BASE_FEATURES, features as base_features
from bot.macro.tools import TOOLS, Toolbox

if TYPE_CHECKING:
    from bot.macro.build_order import MacroPlanner

STOP = "STOP"
TOOL_NAMES: tuple[str, ...] = (STOP, *(t.name for t in TOOLS))
ACTION_COUNT = len(TOOL_NAMES)
_TOOL_INDEX: dict[Intent, int] = {t: i + 1 for i, t in enumerate(TOOLS)}

MAX_PICKS_PER_STEP = 8

TOOL_FEATURES: tuple[str, ...] = (
    *BASE_FEATURES,
    "box_minerals",
    "box_vespene",
    "box_supply",
    "picks_so_far",
    *(f"advice_{name}" for name in TOOL_NAMES),
    *(f"picked_{name}" for name in TOOL_NAMES[1:]),
)


def encode_step(
    box: Toolbox,
    planner: "MacroPlanner",
    race: str,
    distance: float,
    *,
    picks_so_far: int,
    rule_next: Optional[Intent],
    picked_counts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Encode the current game + Toolbox budget + optional advice + LoopedWSP scratchpad."""
    base = base_features(box.state, planner, race, distance, start=False)
    extra = np.array(
        [
            box.minerals / 1000.0,
            box.vespene / 500.0,
            max(0.0, float(box.supply)) / 20.0,
            picks_so_far / float(MAX_PICKS_PER_STEP),
        ],
        dtype=np.float32,
    )
    advice = np.zeros(ACTION_COUNT, dtype=np.float32)
    if rule_next is not None:
        advice[_TOOL_INDEX.get(rule_next, 0)] = 1.0
    scratch = (
        np.asarray(picked_counts, dtype=np.float32)
        if picked_counts is not None
        else np.zeros(len(TOOLS), dtype=np.float32)
    )
    return np.clip(np.concatenate([base, extra, advice, scratch]), 0.0, 3.0)


def legal_mask(box: Toolbox) -> np.ndarray:
    """Boolean mask of length ``ACTION_COUNT``; ``STOP`` (index 0) is always legal."""
    return np.array([True, *box.usable()], dtype=bool)


class MacroToolNet:
    """2-layer tanh MLP with linear skip, loadable from ``.onnx`` or ``.npz``.

    Supports schema-safe feature projection (``col_map``) so an older model
    trained before new features were appended to ``BASE_FEATURES`` continues to
    run without breaking or misaligning ``box_*`` / ``advice_*`` columns.
    """

    def __init__(
        self,
        weights: Optional[dict[str, np.ndarray]] = None,
        *,
        onnx_model=None,
        col_map: Optional[np.ndarray] = None,
        tool_map: Optional[np.ndarray] = None,
        uses_mask: bool = False,
    ):
        self.weights = weights or {}
        self._onnx = onnx_model
        self._col_map = col_map
        self._tool_map = tool_map
        self._supported_indices: Optional[frozenset[int]] = (
            frozenset(int(i) for i in tool_map) if tool_map is not None else None
        )
        self.uses_mask = bool(uses_mask)

    def supports(self, tool: Intent) -> bool:
        """Whether this loaded model has an output head for ``tool``."""
        if self._supported_indices is None:
            return True
        idx = _TOOL_INDEX.get(tool)
        return idx is not None and idx in self._supported_indices

    @classmethod
    def fresh(cls, seed: int = 0, hidden: int = 96) -> "MacroToolNet":
        rng = np.random.default_rng(seed)
        in_dim = len(TOOL_FEATURES)
        w3 = np.zeros((in_dim, ACTION_COUNT), dtype=np.float32)
        advice_start = TOOL_FEATURES.index(f"advice_{TOOL_NAMES[0]}")
        for i in range(ACTION_COUNT):
            w3[advice_start + i, i] = 2.0
        return cls({
            "w1": (rng.normal(size=(in_dim, hidden)) / math.sqrt(in_dim)).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "w2": np.zeros((hidden, ACTION_COUNT), dtype=np.float32),
            "b2": np.zeros(ACTION_COUNT, dtype=np.float32),
            "w3": w3,
        })

    @classmethod
    def wsp(
        cls,
        seed: int = 0,
        hidden: int = 128,
        hidden2: int = 0,
        use_mask: bool = False,
        advice_weight: float = 0.45,
    ) -> "MacroToolNet":
        """Compile Terran macro logic directly into LoopedWSP hidden registers."""
        from bot.macro.wsp import compile_wsp_macro_tools

        base = compile_wsp_macro_tools(
            TOOL_FEATURES,
            TOOL_NAMES,
            hidden=hidden,
            advice_weight=advice_weight,
            seed=seed,
        )
        rng = np.random.default_rng(seed + 17)
        w1 = base["w1"]
        b1 = base["b1"]
        w2 = base["w2"]
        b2 = base["b2"]
        w3 = base["w3"]
        if use_mask:
            pad1 = (rng.normal(size=(ACTION_COUNT, hidden)) * (0.15 / math.sqrt(ACTION_COUNT))).astype(np.float32)
            pad3 = np.zeros((ACTION_COUNT, ACTION_COUNT), dtype=np.float32)
            w1 = np.vstack([w1, pad1]).astype(np.float32)
            w3 = np.vstack([w3, pad3]).astype(np.float32)
        if hidden2 > 0:
            # Lift 1-hidden-layer LoopedWSP registers into a 2-hidden-layer network:
            # pass the first min(hidden, hidden2) WSP register channels cleanly through h2.
            w_mid = (rng.normal(size=(hidden, hidden2)) * (0.15 / math.sqrt(hidden))).astype(np.float32)
            b_mid = np.zeros(hidden2, dtype=np.float32)
            w_out = np.zeros((hidden2, ACTION_COUNT), dtype=np.float32)
            k = min(hidden, hidden2)
            for i in range(k):
                w_mid[i, i] = 1.0
            w_out[:k, :] = w2[:k, :]
            return cls(
                {"w1": w1, "b1": b1, "w2": w_mid, "b2": b_mid, "w_out": w_out, "b_out": b2, "w3": w3},
                uses_mask=use_mask,
            )
        return cls({"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3}, uses_mask=use_mask)

    @staticmethod
    def _build_col_map(feats: tuple[str, ...]) -> Optional[np.ndarray]:
        if feats == TOOL_FEATURES:
            return None
        cur_idx = {name: i for i, name in enumerate(TOOL_FEATURES)}
        if not all(f in cur_idx for f in feats):
            raise ValueError("macro-tool model requires unknown features")
        return np.array([cur_idx[f] for f in feats], dtype=np.int64)

    @staticmethod
    def _build_tool_map(tools: tuple[str, ...]) -> Optional[np.ndarray]:
        if tools == TOOL_NAMES:
            return None
        cur_idx = {name: i for i, name in enumerate(TOOL_NAMES)}
        if not tools or not all(t in cur_idx for t in tools):
            raise ValueError("macro-tool model requires unknown actions")
        return np.array([cur_idx[t] for t in tools], dtype=np.int64)

    @classmethod
    def load(cls, path: str) -> "MacroToolNet":
        if str(path).lower().endswith(".onnx"):
            from bot.onnx_net import OnnxModel

            model = OnnxModel(path)
            feats = tuple(str(f) for f in (model.meta("features") or ()))
            tools = tuple(str(t) for t in (model.meta("tools") or ()))
            if not feats or not tools:
                raise ValueError(f"{path} was made for other macro-tool features or actions")
            col_map = cls._build_col_map(feats)
            tool_map = cls._build_tool_map(tools)
            uses_mask = bool(model.meta("uses_mask"))
            return cls(None, onnx_model=model, col_map=col_map, tool_map=tool_map, uses_mask=uses_mask)
        with np.load(path, allow_pickle=False) as data:
            feats = tuple(str(f) for f in data["features"])
            tools = tuple(str(t) for t in data["tools"])
            if not feats or not tools:
                raise ValueError(f"{path} was made for other macro-tool features or actions")
            col_map = cls._build_col_map(feats)
            tool_map = cls._build_tool_map(tools)
            weights = {k: data[k] for k in ("w1", "b1", "w2", "b2", "w_out", "b_out", "w3") if k in data}
            uses_mask = bool(data["uses_mask"]) if "uses_mask" in data else (
                weights["w1"].shape[0] == len(feats) + len(tools)
            )
            return cls(weights, col_map=col_map, tool_map=tool_map, uses_mask=uses_mask)

    def save(self, path: str) -> None:
        np.savez(
            path,
            features=np.array(TOOL_FEATURES),
            tools=np.array(TOOL_NAMES),
            uses_mask=np.array(self.uses_mask),
            **self.weights,
        )

    def probabilities(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        xin = x[..., self._col_map] if self._col_map is not None else x
        mask_in = mask[..., self._tool_map] if self._tool_map is not None else mask
        if self.uses_mask:
            xin = np.concatenate([xin, mask_in.astype(np.float32)], axis=-1)
        if self._onnx is not None:
            logits = self._onnx.run(xin)
        else:
            w = self.weights
            h = np.tanh(xin @ w["w1"] + w["b1"])
            if "w_out" in w:
                h = np.tanh(h @ w["w2"] + w["b2"])
                logits = h @ w["w_out"] + w["b_out"]
            else:
                logits = h @ w["w2"] + w["b2"]
            if "w3" in w:
                logits = logits + xin @ w["w3"]
        if self._tool_map is not None:
            full = np.full(mask.shape, -1e9, dtype=np.float32)
            full[..., self._tool_map] = logits
            logits = full
        masked = np.where(mask, logits, -np.inf)
        shifted = np.exp(masked - masked.max())
        return shifted / shifted.sum()


class ToolPicker:
    """Drives or records sequential macro tool picks on top of ``Toolbox``."""

    def __init__(
        self,
        net: Optional[MacroToolNet] = None,
        *,
        record: bool = False,
        greedy: bool = True,
        explore_eps: float = 0.025,
        use_advice: bool = True,
        seed: Optional[int] = None,
    ):
        self.net = net
        self.record = record
        self.greedy = greedy
        self.explore_eps = explore_eps
        self.use_advice = use_advice
        self.rng = np.random.default_rng(seed)
        self.rows: list[tuple[np.ndarray, np.ndarray, int, float]] = []

    def plan(
        self,
        state: MacroState,
        planner: "MacroPlanner",
        race: str,
        distance: float,
        rule_intents: list[Intent],
    ) -> list[Intent]:
        """Return intents for this macro step.

        If ``self.net`` is ``None`` (record-only mode), returns ``rule_intents``
        unchanged while logging the rule's sequential tool choices for imitation.
        """
        stance = rule_intents[-1] if rule_intents and rule_intents[-1] in STANCES else Intent.DEFEND
        rule_tools = [i for i in rule_intents if i in _TOOL_INDEX]
        box = Toolbox(state)

        if self.net is None:
            if self.record:
                self._record_rule_sequence(box, planner, race, distance, rule_tools)
            return rule_intents

        picked: list[Intent] = []
        picked_counts = np.zeros(len(TOOLS), dtype=np.float32)
        rule_cursor = 0
        militia_idx = _TOOL_INDEX[Intent.MILITIA]
        for step in range(MAX_PICKS_PER_STEP):
            while rule_cursor < len(rule_tools) and (
                not box.can(rule_tools[rule_cursor]) or not self.net.supports(rule_tools[rule_cursor])
            ):
                rule_cursor += 1
            raw_advice = rule_tools[rule_cursor] if rule_cursor < len(rule_tools) else None
            advice = raw_advice if self.use_advice else None
            mask = legal_mask(box)
            if not mask[1:].any():
                break
            x = encode_step(
                box,
                planner,
                race,
                distance,
                picks_so_far=step,
                rule_next=advice,
                picked_counts=picked_counts,
            )
            probs = self.net.probabilities(x, mask)
            if self.greedy:
                choice = int(np.argmax(probs))
                p_chosen = float(max(probs[choice], 1e-8))
            else:
                # Top-3 counterfactual exploration across plausible legal tools
                # (never randomly pulling mining SCVs as MILITIA unless advised).
                explore_mask = mask.copy()
                if raw_advice != Intent.MILITIA:
                    explore_mask[militia_idx] = False
                legal_idx = np.flatnonzero(explore_mask)
                if len(legal_idx) <= 1:
                    choice = int(np.argmax(probs))
                    p_chosen = float(max(probs[choice], 1e-8))
                else:
                    k_top = min(3, len(legal_idx))
                    topk = legal_idx[np.argsort(probs[legal_idx])[-k_top:]]
                    mixed = np.zeros(ACTION_COUNT, dtype=np.float64)
                    mixed[topk[-1]] = 1.0 - self.explore_eps
                    share = self.explore_eps / max(1, k_top - 1)
                    for alt in topk[:-1]:
                        mixed[alt] = share
                    choice = int(self.rng.choice(ACTION_COUNT, p=mixed))
                    p_chosen = float(max(mixed[choice], 1e-8))
            if self.record:
                self.rows.append((x, mask, choice, math.log(p_chosen)))
            if choice == 0:
                break
            tool = TOOLS[choice - 1]
            box.use(tool)
            picked.append(tool)
            picked_counts[choice - 1] += 1.0
            if raw_advice == tool:
                rule_cursor += 1
        picked.append(stance)
        return picked

    def _record_rule_sequence(
        self,
        box: Toolbox,
        planner: "MacroPlanner",
        race: str,
        distance: float,
        rule_tools: list[Intent],
    ) -> None:
        picks = 0
        picked_counts = np.zeros(len(TOOLS), dtype=np.float32)
        for tool in rule_tools:
            if picks >= MAX_PICKS_PER_STEP:
                break
            if not box.can(tool):
                continue
            mask = legal_mask(box)
            x = encode_step(
                box,
                planner,
                race,
                distance,
                picks_so_far=picks,
                rule_next=tool,
                picked_counts=picked_counts,
            )
            self.rows.append((x, mask, _TOOL_INDEX[tool], 0.0))
            box.use(tool)
            picked_counts[_TOOL_INDEX[tool] - 1] += 1.0
            picks += 1
        # Record STOP if other tools were still legal when the rule stopped.
        mask = legal_mask(box)
        if picks < MAX_PICKS_PER_STEP and mask[1:].any():
            x = encode_step(
                box,
                planner,
                race,
                distance,
                picks_so_far=picks,
                rule_next=None,
                picked_counts=picked_counts,
            )
            self.rows.append((x, mask, 0, 0.0))

    def save_game(self, path: str, *, won: float, race: str) -> None:
        if not self.rows:
            return
        x, masks, actions, log_p = zip(*self.rows)
        np.savez_compressed(
            path,
            x=np.array(x, dtype=np.float32),
            masks=np.array(masks, dtype=bool),
            actions=np.array(actions, dtype=np.int64),
            log_p=np.array(log_p, dtype=np.float32),
            won=won,
            race=race,
            features=np.array(TOOL_FEATURES),
            tools=np.array(TOOL_NAMES),
        )
