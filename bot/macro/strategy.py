"""The strategic decisions a model may take over from the rules.

Pure logic, no ``sc2``. A few times a minute the model reads the game and picks
one option for each head below: how to open, what army to build, where the money
goes and whether to fight. ``MacroPlanner`` carries the choice out, and
``legal`` keeps out what cannot work, such as marching with nothing.

Option 0 of every head is ``rules``: leave this one to the planner. A model
that ``decides`` is not offered it. It always names what to do, and what the
rules would have done is only one of the things it reads (``rule_...``): advice
that a fresh model mostly takes and that training is free to turn against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from bot.macro.archetype import ARCHETYPES, ScoutSnapshot, classify_archetype

if TYPE_CHECKING:
    from bot.macro.build_order import MacroPlanner, MacroState

RULES = "rules"
_LEGACY_ADVICE_HEADS: tuple[str, ...] = (
    "opening", "army", "growth", "stance", "air", "workers", "energy",
)
"""Heads whose ``rule_*`` features sit in the legacy middle block of ``FEATURES``."""
HEADS: dict[str, tuple[str, ...]] = {
    "opening": (RULES, "standard", "proxy", "marines", "tanks", "mech"),
    "army": (RULES, "standard", "tanks", "mech"),
    "growth": (RULES, "expand", "barracks", "army"),
    "stance": (RULES, "attack", "hold"),
    "trick": (RULES, "drop"),
    "air": (RULES, "none", "vikings", "fleet"),
    "workers": (RULES, "stay", "leave"),
    "energy": (RULES, "mules", "look"),
    "tempo": (RULES, "standard", "greedy", "all_in"),
    "route": (RULES, "direct", "flank"),
}
NOTHING_ELSE = frozenset({"trick"})
"""Heads whose option 0 means "nothing special" and stays on offer."""
_TAIL_ADVICE_HEADS: tuple[str, ...] = ("tempo", "route")
"""Newer deciding heads whose ``rule_*`` features are appended at the end of ``FEATURES``."""
"""``growth`` is where spare money goes: a base, a Barracks, or only units.
New heads and options go at the end, so that a model from before them can go on."""
SIZES = [len(options) for options in HEADS.values()]

DECIDE_EVERY_SECONDS = 30.0
ARMY_FROM_SECONDS = 210.0
"""Before this there is no army to speak of, only an opening."""
KEEP_ARMY_SECONDS = 150.0
"""An army plan stands this long. Asked every time, a model that is trying
things out goes from Factories to Barracks and back, pays for both and learns
nothing about either."""
RULES_BIAS = 2.5
PLAY_WITHIN = 0.5
"""Default relative-probability threshold for mixed-strategy heads."""
HEAD_PLAY_WITHIN: dict[str, float] = {
    "opening": 0.45,
    "army": 0.75,
    "growth": 0.90,
    "stance": 0.92,
    "trick": 0.45,
    "air": 0.90,
    "workers": 0.92,
    "energy": 0.90,
    "tempo": 0.55,
    "route": 0.55,
}
"""Separate strategic mixed-strategy diversity (``opening``, ``trick``, and
150 s committed ``army``) from 30 s operational heads (``stance``, ``growth``,
``air``, ``workers``, ``energy``) so winning pushes are never randomly recalled
mid-map when ``hold`` sits at 35-45%."""

_SCALES: dict[str, float] = {
    "game_seconds": 600, "minerals": 1000, "vespene": 500, "supply_used": 200, "workers": 60,
    "bases": 4, "bases_pending": 1, "bases_mined_out": 2, "barracks": 8, "barracks_pending": 3,
    "factories": 4, "starports": 2, "engineering_bays": 2, "armories": 2, "bunkers": 3,
    "army_supply": 100, "marines": 50, "marauders": 25, "medivacs": 8, "tanks": 10, "hellions": 15,
    "thors": 5, "vikings": 10, "stimpack_done": 1, "combat_shield_done": 1,
    "infantry_weapons_level": 3, "infantry_armor_level": 3, "vehicle_weapons_level": 3,
    "enemy_army_supply_seen": 100, "enemy_army_supply_known": 100, "enemy_army_unseen_seconds": 120,
    "enemy_in_our_base": 1, "base_threat_supply": 30, "cloak_tech_seen": 1, "enemy_viking_tech": 1,
    "proxies": 4, "proxy_guns": 4, "army_value_lost": 5000, "value_killed": 5000,
}
_OPENINGS = ("UNKNOWN", "ECONOMIC", "RUSH", "PROXY")
_RACES = ("Terran", "Protoss", "Zerg")
FEATURES: tuple[str, ...] = (
    *_SCALES,
    "enemy_armored", "enemy_air", "enemy_other",
    *(f"reads_{o.lower()}" for o in _OPENINGS),
    *(f"against_{r.lower()}" for r in _RACES),
    "distance", "attacking", "rush_active", "makes_tanks", "makes_mech", "in_opening",
    *(f"rule_{head}_{o}" for head in _LEGACY_ADVICE_HEADS for o in HEADS[head][1:]),
    "enemy_bases", "recent_trade", "enemy_high_tech", "worker_delta", "army_delta",
    "enemy_attack_upgrade", "enemy_armor_upgrade", "enemy_workers_seen",
    "enemy_refineries", "enemy_prod_buildings", "enemy_tech_buildings",
    "saturation_ratio", "bank_ratio", "winrate_ema", "winrate_delta_30s",
    *(f"arch_{a.lower()}" for a in ARCHETYPES),
    "net_trade_total", "trade_efficiency", "production_capacity",
    *(f"rule_{head}_{o}" for head in _TAIL_ADVICE_HEADS for o in HEADS[head][1:]),
    "loss_share", "fog_blindness",
)
"""New ones go at the end; models and games from before them can go on."""


@dataclass(frozen=True)
class Orders:
    """What the model asks of the planner until its next decision."""

    army: str = RULES
    growth: str = RULES
    stance: str = RULES
    trick: str = RULES
    air: str = RULES
    workers: str = RULES
    energy: str = RULES
    tempo: str = RULES
    route: str = RULES


def known_features(names) -> int:
    """How many of ours a file with these ``names`` has, all from the start."""
    if tuple(names) != FEATURES[:len(names)]:
        raise ValueError("made for other features")
    return len(names)


def features(
    s: "MacroState", planner: "MacroPlanner", race: str, distance: float, *, start: bool = False
) -> np.ndarray:
    """The game as the model sees it. ``distance`` is between the two mains."""
    c = s.enemy_composition
    row = [float(getattr(s, name)) / scale for name, scale in _SCALES.items()]
    row += [c.armored / 50, c.air / 50, c.other / 50]
    row += [float(s.enemy_opening.name == o) for o in _OPENINGS]
    row += [float(race == r) for r in _RACES]
    row += [
        distance / 150, float(planner.attacking), float(planner.rush_active),
        float(planner.cfg.max_tanks > 0), float(planner.is_mech),
        float(planner.cfg.until_seconds < math.inf),
    ]
    advice = planner.advice(s, race, start=start)
    row += [
        float(advice.get(head) == o)
        for head in _LEGACY_ADVICE_HEADS for o in HEADS[head][1:]
    ]
    row += [
        float(s.enemy_bases) / 4.0,
        float(s.recent_trade) / 3000.0 + 1.5,
        float(s.enemy_high_tech) / 10.0,
        float(s.worker_delta) / 20.0 + 1.5,
        float(s.army_delta) / 50.0 + 1.5,
        float(s.enemy_attack_upgrade) / 3.0,
        float(s.enemy_armor_upgrade) / 3.0,
        float(s.enemy_workers_seen) / 40.0,
        float(s.enemy_refineries) / 6.0,
        float(s.enemy_prod_buildings) / 10.0,
        float(s.enemy_tech_buildings) / 4.0,
        float(s.workers) / max(1.0, float(s.ideal_workers or (s.bases * 22) or 16)),
        float(s.minerals + s.vespene) / max(200.0, float(s.supply_used) * 25.0),
        float(s.winrate_ema),
        float(s.winrate_delta_30s) + 1.5,
    ]
    c_total = max(1e-6, float(c.total))
    arch_p = classify_archetype(ScoutSnapshot(
        game_seconds=float(s.game_seconds),
        enemy_bases=int(s.enemy_bases),
        enemy_army_supply=float(c.total),
        enemy_armored_share=float(c.armored) / c_total if c.total > 0 else 0.0,
        enemy_air_share=float(c.air) / c_total if c.total > 0 else 0.0,
        enemy_viking_prey=float(c.viking_prey),
        enemy_cloak_tech=bool(s.cloak_tech_seen),
        enemy_viking_tech=bool(s.enemy_viking_tech),
        rush_active=bool(planner.rush_active),
        proxies=int(s.proxies),
        enemy_army_delta_60s=float(getattr(s, "enemy_army_delta", 0.0)),
    ))
    row += [float(p) for p in arch_p]
    total_lost = float(s.army_value_lost) + float(getattr(s, "economy_value_lost", 0.0))
    killed = float(s.value_killed)
    row += [
        (killed - total_lost) / 10000.0 + 1.5,
        (killed + 500.0) / max(500.0, total_lost + 500.0),
        float(planner.supply_growth_per_second(s)) * 2.0,
    ]
    row += [
        float(advice.get(head) == o)
        for head in _TAIL_ADVICE_HEADS for o in HEADS[head][1:]
    ]
    est_eco = max(1500.0, float(s.workers) * 45.0 * (float(s.game_seconds) / 60.0) + 600.0)
    row += [
        total_lost / est_eco,
        min(1.0, float(s.enemy_army_unseen_seconds) / 90.0),
    ]
    return np.clip(np.array(row, dtype=np.float32), 0.0, 3.0)


def legal(
    s: "MacroState", planner: "MacroPlanner", *, start: bool, decides: bool = False
) -> list[np.ndarray]:
    """Which options of each head can be carried out now."""
    masks = _possible(s, planner, start=start)
    if decides:
        for head, mask in zip(HEADS, masks):
            if head not in NOTHING_ELSE and mask[1:].any():
                mask[0] = False
    return masks


def _possible(s: "MacroState", planner: "MacroPlanner", *, start: bool) -> list[np.ndarray]:
    masks = [np.zeros(n, dtype=bool) for n in SIZES]
    for mask in masks:
        mask[0] = True
    opening, army, growth, stance, trick, air, workers, energy, tempo, route = masks
    if start:
        opening[:] = True
        return masks
    cfg = planner.cfg
    if s.game_seconds >= ARMY_FROM_SECONDS and cfg.until_seconds == math.inf:
        army[:] = True
        air[:] = True
    if s.barracks >= 1:
        workers[:] = True
        energy[:] = True
        route[:] = True
    calm = not (s.enemy_in_our_base or s.proxies or planner.rush_active)
    if s.barracks >= 1 and calm:
        growth[1] = s.bases_pending == 0
        growth[2] = s.barracks + s.barracks_pending < cfg.max_barracks_floating
        growth[3] = True
        tempo[:] = True
    if calm:
        stance[1] = s.army_supply > cfg.retreat_army_supply
        stance[2] = s.supply_used < cfg.max_out_supply
        trick[1] = s.can_drop
    return masks


class StrategyNet:
    """A small network from the features to a probability per option.

    Accepts either NumPy weights (``.npz``, used during training) or an exported
    ONNX graph (``.onnx``, preferred at inference time).
    """

    def __init__(
        self,
        weights: Optional[dict[str, np.ndarray]] = None,
        decides: bool = False,
        *,
        onnx_model=None,
        onnx_sizes: Optional[list[int]] = None,
    ):
        self.weights = weights or {}
        if weights is not None and "w3" not in weights:
            weights["w3"] = np.zeros((len(FEATURES), sum(SIZES)), dtype=np.float32)
        self.decides = decides
        self._onnx = onnx_model
        self._onnx_sizes = onnx_sizes

    def deciding(self) -> "StrategyNet":
        """This model without the option of leaving things to the rules. It
        starts by taking their advice about as often as it left things to them."""
        if not self.weights:
            raise ValueError("deciding() requires trainable weights, not an ONNX export")
        weights = {k: v.copy() for k, v in self.weights.items()}
        at = 0
        for head, options in HEADS.items():
            if head not in NOTHING_ELSE:
                for i, o in enumerate(options[1:], 1):
                    weights["w3"][FEATURES.index(f"rule_{head}_{o}"), at + i] = RULES_BIAS
            at += len(options)
        return StrategyNet(weights, decides=True)

    @classmethod
    def fresh(cls, seed: int = 0, hidden: int = 64) -> "StrategyNet":
        rng = np.random.default_rng(seed)
        bias = np.concatenate([[RULES_BIAS] + [0.0] * (n - 1) for n in SIZES])
        return cls({
            "w1": (rng.normal(size=(len(FEATURES), hidden)) / math.sqrt(len(FEATURES))).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "w2": np.zeros((hidden, sum(SIZES)), dtype=np.float32),
            "b2": bias.astype(np.float32),
        })

    @classmethod
    def load(cls, path: str) -> "StrategyNet":
        if str(path).lower().endswith(".onnx"):
            from bot.onnx_net import OnnxModel

            model = OnnxModel(path)
            features_meta = model.meta("features")
            sizes = [int(n) for n in (model.meta("sizes") or [])]
            if features_meta is None or not sizes:
                raise ValueError(f"{path} is missing strategy metadata")
            known_features(features_meta)
            if sizes != SIZES[:len(sizes)]:
                raise ValueError(f"{path} was made for other options")
            decides = bool(model.meta("decides", False))
            return cls(None, decides, onnx_model=model, onnx_sizes=sizes)
        with np.load(path, allow_pickle=False) as data:
            sizes = [int(n) for n in data["sizes"]]
            known = known_features(data["features"])
            if sizes != SIZES[:len(sizes)]:
                raise ValueError(f"{path} was made for other options")
            weights = {k: data[k] for k in ("w1", "b1", "w2", "b2", "w3") if k in data}
            decides = bool(data["decides"]) if "decides" in data else False
        if "w3" not in weights:
            weights["w3"] = np.zeros((known, sum(sizes)), dtype=np.float32)
        for name in ("w1", "w3"):
            weights[name] = np.pad(weights[name], ((0, len(FEATURES) - known), (0, 0)))
        for n in SIZES[len(sizes):]:
            # Heads added since: as in a fresh model, mostly the rules.
            weights["w2"] = np.pad(weights["w2"], ((0, 0), (0, n)))
            weights["w3"] = np.pad(weights["w3"], ((0, 0), (0, n)))
            weights["b2"] = np.append(weights["b2"], np.float32([RULES_BIAS] + [0.0] * (n - 1)))
        return cls(weights, decides)

    def save(self, path: str) -> None:
        np.savez(path, features=np.array(FEATURES), sizes=np.array(SIZES),
                 decides=self.decides, **self.weights)

    def probabilities(self, x: np.ndarray, masks: list[np.ndarray]) -> list[np.ndarray]:
        if self._onnx is not None:
            logits = self._onnx.run(x)
            if self._onnx_sizes is not None and len(self._onnx_sizes) < len(SIZES):
                extra = np.concatenate(
                    [np.float32([RULES_BIAS] + [0.0] * (n - 1)) for n in SIZES[len(self._onnx_sizes):]]
                )
                logits = np.concatenate([logits, extra])
        else:
            w = self.weights
            logits = np.tanh(x @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"] + x @ w["w3"]
        out, at = [], 0
        for mask in masks:
            part = np.where(mask, logits[at:at + len(mask)], -np.inf)
            part = np.exp(part - part.max())
            out.append(part / part.sum())
            at += len(mask)
        return out


class Strategist:
    """Asks the model at the right moments and remembers what it answered."""

    def __init__(self, net: StrategyNet, *, explore: bool = False, seed: Optional[int] = None):
        self.net = net
        self.explore = explore
        self.rng = np.random.default_rng(seed)
        self.rows: list[tuple[float, np.ndarray, np.ndarray, list[int], float]] = []
        self._next = 0.0
        self._last_ask = -math.inf
        self._army: Optional[int] = None
        self._army_until = 0.0
        self._seen_in_base = False
        self._seen_air_tech = False
        self._seen_cloak = False
        self._seen_high_tech = 0

    def open(self, s: "MacroState", planner: "MacroPlanner", race: str, distance: float) -> str:
        """How to open; ``rules`` keeps the usual choice against this race."""
        return self._ask(s, planner, race, distance, start=True)["opening"]

    def _urgent(self, s: "MacroState") -> bool:
        """Key battlefield changes that should wake strategy early instead of waiting 30 s."""
        in_base = bool(s.enemy_in_our_base)
        air_tech = bool(s.enemy_viking_tech)
        cloak = bool(s.cloak_tech_seen)
        high_tech = int(getattr(s, "enemy_high_tech", 0))
        urgent = (
            (in_base and not self._seen_in_base)
            or (air_tech and not self._seen_air_tech)
            or (cloak and not self._seen_cloak)
            or (high_tech >= self._seen_high_tech + 2)
        )
        if air_tech and not self._seen_air_tech:
            # Allow immediate pivot away from Mech when enemy sky tech is scouted.
            self._army_until = 0.0
        self._seen_in_base = in_base
        self._seen_air_tech = air_tech
        self._seen_cloak = cloak
        self._seen_high_tech = max(self._seen_high_tech, high_tech)
        return urgent

    def orders(self, s: "MacroState", planner: "MacroPlanner", race: str,
               distance: float) -> Optional[Orders]:
        """New orders on schedule (30 s) or early on urgent scout/threat events."""
        urgent = self._urgent(s)
        if s.game_seconds < self._next and not (urgent and s.game_seconds - self._last_ask >= 8.0):
            return None
        self._last_ask = s.game_seconds
        self._next = s.game_seconds + DECIDE_EVERY_SECONDS
        picked = self._ask(s, planner, race, distance, start=False)
        return Orders(**{head: option for head, option in picked.items() if head != "opening"})

    def _ask(self, s, planner, race, distance, *, start: bool) -> dict[str, str]:
        x = features(s, planner, race, distance, start=start)
        masks = legal(s, planner, start=start, decides=self.net.decides)
        army = masks[list(HEADS).index("army")]
        asked_army = bool(army[1:].any())
        if self._army is not None and s.game_seconds < self._army_until:
            # Not a decision, so nothing to learn from: one option, certain.
            army[:] = False
            army[self._army] = True
            asked_army = False
        choice, log_p = [], 0.0
        for head, p in zip(HEADS, self.net.probabilities(x, masks)):
            within = HEAD_PLAY_WITHIN.get(head, PLAY_WITHIN)
            drawn = p if self.explore else np.where(p >= within * p.max(), p, 0.0)
            i = int(self.rng.choice(len(p), p=drawn / drawn.sum()))
            choice.append(i)
            log_p += math.log(p[i])
        if asked_army:
            self._army = choice[list(HEADS).index("army")]
            self._army_until = s.game_seconds + KEEP_ARMY_SECONDS
        self.rows.append((s.game_seconds, x, np.concatenate(masks), choice, log_p))
        return {head: options[i] for (head, options), i in zip(HEADS.items(), choice)}

    def save_game(self, path: str, *, won: float, race: str) -> None:
        """One game's decisions and its outcome, for training."""
        t, x, masks, choice, log_p = zip(*self.rows)
        np.savez_compressed(
            path, t=np.array(t), x=np.array(x), masks=np.array(masks), choice=np.array(choice),
            log_p=np.array(log_p), won=won, race=race, features=np.array(FEATURES),
        )
