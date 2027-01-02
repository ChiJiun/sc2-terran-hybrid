"""Regression tests for the v2.1.0 codebase deep-audit fixes."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from bot.macro.build_order import Intent, MacroPlanner, MacroState, OPENINGS
from bot.macro.tool_policy import ACTION_COUNT, TOOL_FEATURES, TOOL_NAMES, MacroToolNet
from bot.micro.targeting import best_target
from bot.tactics.army import Sweep
from train.macro_tools import update


def _fake_unit(tag: int, name: str, x: float, y: float, *, flying: bool = False,
               can_attack_air: bool = True, is_attacking: bool = False,
               order_target=None):
    calls = []

    class _Pos:
        def __init__(self, px, py):
            self.x, self.y = px, py

        def distance_to(self, other):
            return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5

    u = SimpleNamespace(
        tag=tag,
        type_id=SimpleNamespace(name=name),
        position=_Pos(x, y),
        is_flying=flying,
        can_attack_air=can_attack_air,
        is_attacking=is_attacking,
        order_target=order_target,
        health=45.0,
        health_max=45.0,
        shield=0.0,
        shield_max=0.0,
        radius=0.375,
        attack=lambda t: calls.append(("attack", t.tag)),
        calls=calls,
    )
    return u


def test_macro_tools_update_zero_kl_at_zero_lr():
    """PPO ratio & KL must compare against prior_log_probs, not raw told."""
    net = MacroToolNet.fresh(hidden=16, seed=0)
    rng = np.random.default_rng(42)
    n = 32
    x = rng.normal(size=(n, len(TOOL_FEATURES))).astype(np.float32)
    masks = np.ones((n, ACTION_COUNT), dtype=bool)
    actions = rng.integers(0, ACTION_COUNT, size=n)
    # Deliberately pass teacher-like 0.0 log_p (previously caused huge fake KL)
    old_lp = np.zeros(n, dtype=np.float32)
    won = np.array([1.0] * (n // 2) + [0.0] * (n - n // 2), dtype=np.float32)

    _, report = update(net, x, masks, actions, old_lp, won, epochs=2, lr=0.0, seed=0)
    assert report["kl"] < 1e-5
    assert report["epochs"] == 2.0


def test_macro_tools_update_lifts_42_to_53_tools():
    """Lifting an older 42-tool checkpoint to 53 tools must not crash."""
    old_tools = TOOL_NAMES[:42]
    n_feat = len(TOOL_FEATURES)
    old_n = len(old_tools)
    h1, h2 = 16, 12
    weights = {
        "w1": np.zeros((n_feat + old_n, h1), dtype=np.float32),
        "b1": np.zeros((h1,), dtype=np.float32),
        "w2": np.zeros((h1, h2), dtype=np.float32),
        "b2": np.zeros((h2,), dtype=np.float32),
        "w_out": np.zeros((h2, old_n), dtype=np.float32),
        "b_out": np.zeros((old_n,), dtype=np.float32),
        "w3": np.zeros((n_feat + old_n, old_n), dtype=np.float32),
    }
    tool_map = MacroToolNet._build_tool_map(old_tools)
    base = MacroToolNet(weights, tool_map=tool_map, uses_mask=True)

    rng = np.random.default_rng(7)
    n = 16
    x = rng.normal(size=(n, n_feat)).astype(np.float32)
    masks = np.ones((n, ACTION_COUNT), dtype=bool)
    actions = rng.integers(0, ACTION_COUNT, size=n)
    old_lp = np.full(n, -1.0, dtype=np.float32)
    won = np.array([1.0, 0.0] * (n // 2), dtype=np.float32)

    lifted, report = update(base, x, masks, actions, old_lp, won, epochs=1, lr=1e-4, seed=0)
    assert lifted.weights["w1"].shape == (n_feat + ACTION_COUNT, h1)
    assert lifted.weights["w_out"].shape == (h2, ACTION_COUNT)
    assert lifted.weights["w3"].shape == (n_feat + ACTION_COUNT, ACTION_COUNT)
    assert report["epochs"] == 1.0


def test_dispatcher_attack_dedup_requires_is_attacking():
    """Unit with matching order_target but is_attacking=False must still get attack order."""
    from bot.micro.dispatcher import MicroDispatcher

    disp = MicroDispatcher(bot=SimpleNamespace())
    enemy = _fake_unit(99, "ZEALOT", 5.0, 0.0)
    idle_marine = _fake_unit(1, "MARINE", 0.0, 0.0, is_attacking=False, order_target=99)
    attacking_marine = _fake_unit(2, "MARINE", 0.0, 0.0, is_attacking=True, order_target=99)

    disp._attack(idle_marine, enemy)
    disp._attack(attacking_marine, enemy)
    assert idle_marine.calls == [("attack", 99)]
    assert attacking_marine.calls == []


def test_ground_only_does_not_target_flyers():
    """Marauder/Hellion facing only flyers must return no attackable target."""
    from bot.micro.dispatcher import MicroDispatcher

    overlord = _fake_unit(10, "OVERLORD", 3.0, 0.0, flying=True)
    marauder = _fake_unit(1, "MARAUDER", 0.0, 0.0, can_attack_air=False)
    hellion = _fake_unit(2, "HELLION", 0.0, 0.0, can_attack_air=False)

    assert MicroDispatcher._attackable(marauder, [overlord]) == []
    assert MicroDispatcher._attackable(hellion, [overlord]) == []
    assert best_target(marauder, [overlord]) is None
    assert best_target(hellion, [overlord]) is None


def test_sweep_max_size_override():
    """Overwhelming mop-up can send more than default self.size=6 sweepers."""
    sweep = Sweep(size=6)
    positions = {i: (0.0, 0.0) for i in range(20)}
    expansions = [(float(i * 20), 0.0) for i in range(1, 15)]
    assignments = sweep.targets(
        positions, spare=12, enemy_start=(100.0, 100.0), expansions=expansions, now=100.0, max_size=12
    )
    assert len(assignments) == 12


def test_air_response_liberator_cap_and_non_reserving():
    """_plan_air_response must track Liberators locally and not over-queue past 4."""
    bo = MacroPlanner(OPENINGS["mech"])
    state = MacroState(
        minerals=2000,
        vespene=1000,
        supply_used=120,
        supply_cap=160,
        supply_left=40,
        starports=4,
        starports_idle=6,
        vikings=6,
        medivacs=4,
        liberators=3,
    )
    calls = []

    def want(intent, reserve=True):
        calls.append((intent, reserve))
        return True

    bo._plan_air_response(state, want, idle=6, bare_idle=0)
    lib_calls = [(i, r) for i, r in calls if i is Intent.TRAIN_LIBERATOR]
    assert len(lib_calls) == 1
    assert lib_calls[0][1] is False
