"""The strategic decisions a model may take over from the rules.

Pure logic, no ``sc2``. A few times a minute the model reads the game and picks
one option for each head below: how to open, what army to build, where the money
goes and whether to fight. ``MacroPlanner`` carries the choice out, and
``legal`` keeps out what cannot work, such as marching with nothing.

Option 0 of every head is ``rules``: leave this one to the planner. A fresh
model favours it, so training starts from the strength of the rules and learns
where to depart from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from bot.macro.build_order import MacroPlanner, MacroState

RULES = "rules"
HEADS: dict[str, tuple[str, ...]] = {
    "opening": (RULES, "standard", "proxy", "marines", "tanks", "mech"),
    "army": (RULES, "standard", "tanks", "mech"),
    "growth": (RULES, "expand", "barracks", "army"),
    "stance": (RULES, "attack", "hold"),
    "trick": (RULES, "drop"),
}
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
"""In a real game only options at least this likely, relative to the best one,
are drawn from: varied enough to be hard to read, never a wild guess."""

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
)


@dataclass(frozen=True)
class Orders:
    """What the model asks of the planner until its next decision."""

    army: str = RULES
    growth: str = RULES
    stance: str = RULES
    trick: str = RULES


def features(s: "MacroState", planner: "MacroPlanner", race: str, distance: float) -> np.ndarray:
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
    return np.clip(np.array(row, dtype=np.float32), 0.0, 3.0)


def legal(s: "MacroState", planner: "MacroPlanner", *, start: bool) -> list[np.ndarray]:
    """Which options of each head can be carried out now."""
    masks = [np.zeros(n, dtype=bool) for n in SIZES]
    for mask in masks:
        mask[0] = True
    opening, army, growth, stance, trick = masks
    if start:
        opening[:] = True
        return masks
    cfg = planner.cfg
    if s.game_seconds >= ARMY_FROM_SECONDS and cfg.until_seconds == math.inf:
        army[:] = True
    calm = not (s.enemy_in_our_base or s.proxies or planner.rush_active)
    if s.barracks >= 1 and calm:
        growth[1] = s.bases_pending == 0
        growth[2] = s.barracks + s.barracks_pending < cfg.max_barracks_floating
        growth[3] = True
    if calm:
        stance[1] = s.army_supply > cfg.retreat_army_supply
        stance[2] = s.supply_used < cfg.max_out_supply
        trick[1] = s.can_drop
    return masks


class StrategyNet:
    """A small network from the features to a probability per option."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = weights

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
        with np.load(path, allow_pickle=False) as data:
            sizes = [int(n) for n in data["sizes"]]
            if tuple(data["features"]) != FEATURES or sizes != SIZES[:len(sizes)]:
                raise ValueError(f"{path} was made for other features or options")
            weights = {k: data[k] for k in ("w1", "b1", "w2", "b2")}
        for n in SIZES[len(sizes):]:
            # Heads added since: as in a fresh model, mostly the rules.
            weights["w2"] = np.pad(weights["w2"], ((0, 0), (0, n)))
            weights["b2"] = np.append(weights["b2"], np.float32([RULES_BIAS] + [0.0] * (n - 1)))
        return cls(weights)

    def save(self, path: str) -> None:
        np.savez(path, features=np.array(FEATURES), sizes=np.array(SIZES), **self.weights)

    def probabilities(self, x: np.ndarray, masks: list[np.ndarray]) -> list[np.ndarray]:
        w = self.weights
        logits = np.tanh(x @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]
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
        self._army: Optional[int] = None
        self._army_until = 0.0

    def open(self, s: "MacroState", planner: "MacroPlanner", race: str, distance: float) -> str:
        """How to open; ``rules`` keeps the usual choice against this race."""
        return self._ask(s, planner, race, distance, start=True)["opening"]

    def orders(self, s: "MacroState", planner: "MacroPlanner", race: str,
               distance: float) -> Optional[Orders]:
        """New orders, or None while the last ones stand."""
        if s.game_seconds < self._next:
            return None
        self._next = s.game_seconds + DECIDE_EVERY_SECONDS
        picked = self._ask(s, planner, race, distance, start=False)
        return Orders(picked["army"], picked["growth"], picked["stance"], picked["trick"])

    def _ask(self, s, planner, race, distance, *, start: bool) -> dict[str, str]:
        x = features(s, planner, race, distance)
        masks = legal(s, planner, start=start)
        army = masks[list(HEADS).index("army")]
        asked_army = bool(army[1:].any())
        if self._army is not None and s.game_seconds < self._army_until:
            # Not a decision, so nothing to learn from: one option, certain.
            army[:] = False
            army[self._army] = True
            asked_army = False
        choice, log_p = [], 0.0
        for p in self.net.probabilities(x, masks):
            drawn = p if self.explore else np.where(p >= PLAY_WITHIN * p.max(), p, 0.0)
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
