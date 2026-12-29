"""How to take a battle: the choice a model makes every few seconds of one.

Pure logic, no ``sc2``. The rules carry a choice out and keep out what cannot
be done; which one is right is learned from what a battle cost both sides in
the half minute after it (``train/battle.py``). That needs far fewer games than
learning from who won: a game has one winner and a hundred of these choices.

Option 0 is ``rules``: fight as the bot does without a model.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass, fields
from typing import Optional

import numpy as np

OPTIONS = ("rules", "charge", "set_up", "fall_back", "dive", "spare_vikings")
"""``charge``: everyone runs in. ``set_up``: stay among our Tanks while they
dig in. ``fall_back``: back to our side. ``dive``: Marines run in under the
big flyers and shoot nothing else, Vikings with them; left to themselves they
stand and shoot Interceptors, and a Carrier has more of those than they have
time. ``spare_vikings``: Vikings wait behind until there are more of them.
New options and features go at the end, so that older games still count."""
RULES, CHARGE, SET_UP, FALL_BACK, DIVE, SPARE_VIKINGS = range(len(OPTIONS))

DECIDE_EVERY_SECONDS = 5.0
TANKS_TO_SET_UP = 2
TRYING_OUT = 0.3
"""Share of the choices made at random while games are recorded."""


@dataclass(frozen=True)
class Battle:
    """A battle as the model sees it. Supply unless it says otherwise."""

    infantry: float = 0.0
    vehicles: float = 0.0
    tanks: float = 0.0
    tanks_dug_in: float = 0.0
    health: float = 1.0
    medivacs: float = 0.0
    army: float = 0.0
    enemy_ground: float = 0.0
    enemy_air: float = 0.0
    enemy_buildings: float = 0.0
    enemy_known: float = 0.0
    guns: float = 0.0
    gun_distance: float = 40.0
    tank_to_gun: float = 40.0
    enemy_distance: float = 40.0
    from_home: float = 0.0
    from_enemy_home: float = 0.0
    attacking: float = 0.0
    stim: float = 0.0
    shield: float = 0.0
    weapons: float = 0.0
    supply_used: float = 0.0
    seconds: float = 0.0
    battle_seconds: float = 0.0
    flyers: float = 0.0
    flyer_distance: float = 40.0
    vikings: float = 0.0


FEATURES = tuple(f.name for f in fields(Battle))
_SCALE = np.array([
    40, 40, 10, 10, 1, 8, 100, 60, 30, 5, 100, 6, 20, 20, 20, 100, 100, 1, 1, 1, 3, 200, 900, 60,
    40, 20, 10,
], dtype=np.float32)


def encode(b: Battle) -> np.ndarray:
    return np.clip(np.array(astuple(b), dtype=np.float32) / _SCALE, 0.0, 3.0)


def legal(b: Battle, *, at_home: bool) -> np.ndarray:
    mask = np.ones(len(OPTIONS), dtype=bool)
    mask[SET_UP] = b.tanks >= TANKS_TO_SET_UP
    mask[FALL_BACK] = not at_home
    mask[DIVE] = b.flyers > 0 and b.infantry > 0
    mask[SPARE_VIKINGS] = b.vikings > 0 and b.enemy_air > 0
    return mask


class BattleNet:
    """What each option is expected to gain, in thousands of resources.

    Supports both NumPy weights (``.npz``) and ONNX (``.onnx``).
    """

    def __init__(self, weights: Optional[dict[str, np.ndarray]] = None, *, onnx_model=None):
        self.weights = weights or {}
        self._onnx = onnx_model

    @classmethod
    def load(cls, path: str) -> "BattleNet":
        if str(path).lower().endswith(".onnx"):
            from bot.onnx_net import OnnxModel

            model = OnnxModel(path)
            features_meta = model.meta("features")
            options_meta = model.meta("options")
            if tuple(features_meta or ()) != FEATURES or tuple(options_meta or ()) != OPTIONS:
                raise ValueError(f"{path} was made for other features or options")
            return cls(None, onnx_model=model)
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["features"]) != FEATURES or tuple(data["options"]) != OPTIONS:
                raise ValueError(f"{path} was made for other features or options")
            return cls({k: data[k] for k in ("w1", "b1", "w2", "b2")})

    def save(self, path: str) -> None:
        np.savez(path, features=np.array(FEATURES), options=np.array(OPTIONS), **self.weights)

    def worth(self, x: np.ndarray) -> np.ndarray:
        if self._onnx is not None:
            return self._onnx.run(x)
        w = self.weights
        return np.tanh(x @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]


class BattleChoice:
    """Chooses, stands by it for a few seconds, and remembers it for training."""

    def __init__(
        self, net: Optional[BattleNet] = None, *, explore: bool = False,
        seed: Optional[int] = None,
    ):
        self.net = net
        self.explore = explore
        self.rng = np.random.default_rng(seed)
        self.rows: list[tuple[float, np.ndarray, np.ndarray, int, float]] = []
        self.scores: list[tuple[float, float, float]] = []
        self._until = -math.inf
        self._decided_at = -math.inf
        self._last_health = 1.0
        self._last_enemy = 0.0
        self._last_guns = 0.0
        self._choice = RULES

    def _battle_shock(self, battle: Battle, now: float) -> bool:
        """Wake early if a fight suddenly turns (ambush, storm/baneling hit, new tanks)."""
        if now - self._decided_at < 1.5:
            return False
        enemy_now = battle.enemy_ground + battle.enemy_air
        return (
            (self._last_health - battle.health >= 0.25)
            or (enemy_now - self._last_enemy >= 12.0)
            or (battle.guns > self._last_guns)
        )

    def pick(self, battle: Battle, *, at_home: bool, now: float) -> int:
        mask = legal(battle, at_home=at_home)
        if now < self._until and mask[self._choice] and not self._battle_shock(battle, now):
            return self._choice
        self._decided_at = now
        self._last_health = battle.health
        self._last_enemy = battle.enemy_ground + battle.enemy_air
        self._last_guns = battle.guns
        self._until = now + DECIDE_EVERY_SECONDS
        x = encode(battle)
        p = np.zeros(len(OPTIONS))
        best = RULES
        if self.net is not None:
            best = int(np.argmax(np.where(mask, self.net.worth(x), -np.inf)))
        if self.explore:
            trying = 1.0 if self.net is None else TRYING_OUT
            p[mask] = trying / mask.sum()
            p[best] += 1.0 - trying
        else:
            p[best] = 1.0
        self._choice = int(self.rng.choice(len(p), p=p))
        self.rows.append((now, x, mask, self._choice, float(p[self._choice])))
        return self._choice

    def note_score(self, now: float, killed: float, lost: float) -> None:
        """Resources destroyed and lost so far, about once a second."""
        if self.explore and (not self.scores or now - self.scores[-1][0] >= 1.0):
            self.scores.append((now, killed, lost))

    def save_game(self, path: str, *, won: float) -> None:
        t, x, masks, choice, p = zip(*self.rows)
        np.savez_compressed(
            path, t=np.array(t), x=np.array(x), masks=np.array(masks), choice=np.array(choice),
            p=np.array(p), scores=np.array(self.scores), won=won,
            features=np.array(FEATURES), options=np.array(OPTIONS),
        )
