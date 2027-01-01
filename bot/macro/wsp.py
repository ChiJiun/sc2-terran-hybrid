"""Differentiable Looped Weight-Space Programming (Diff-LoopedWSP) compiler.

Inspired by MBZUAI's *Looped Weight-Space Programming* (``mbzuai-oryx/LoopedWSP``),
this module compiles Terran domain logic directly into smooth, differentiable
``tanh`` register neurons of our looped ``MacroToolNet`` and 10-head ``StrategyNet``
instead of trapping strategic rules in immutable Python ``if/else`` branches.

Key properties
--------------
1. **Bipolar-to-Unipolar Smooth Logic Gates**:
   Each compiled hidden neuron ``k`` uses ``0.5 * alpha * tanh(g * (c . x - theta)) + 0.5 * alpha``,
   contributing ``~0`` below threshold ``theta`` and ``+alpha`` above ``theta``,
   with strictly positive gradients ``1 - tanh^2(z) > 0`` everywhere so subsequent
   Pro-Replay Distillation and TD(lambda) RL can continuously tune every threshold
   ``b1[k]`` and priority weight ``w2[k, a]``.
2. **Loop Working-Memory Self-Inhibition**:
   ``MacroToolNet`` runs recurrently up to ``MAX_PICKS_PER_STEP`` passes per macro
   tick over the ``Toolbox`` registers, reading ``picked_<TOOL>`` working-memory
   registers so single-dispatch buildings self-inhibit after firing once in a loop.
3. **Pure NumPy, Zero ``torch`` / ``sc2`` Dependency**:
   Safe inside ``bot/`` under all ladder zip architectural constraints.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def compile_wsp_macro_tools(
    tool_features: Sequence[str],
    tool_names: Sequence[str],
    *,
    hidden: int = 128,
    advice_weight: float = 0.45,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Compile Terran macro domain logic into ``MacroToolNet`` weight matrices."""
    in_dim = len(tool_features)
    out_dim = len(tool_names)
    if hidden < 33:
        raise ValueError("hidden must be >= 33 for WSP register allocation")

    f_idx = {name: i for i, name in enumerate(tool_features)}
    a_idx = {name: i for i, name in enumerate(tool_names)}

    rng = np.random.default_rng(seed)
    w1 = np.zeros((in_dim, hidden), dtype=np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = np.zeros((hidden, out_dim), dtype=np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)
    w3 = np.zeros((in_dim, out_dim), dtype=np.float32)

    # STOP termination threshold: once all urgent/profitable gates in the loop
    # are satisfied or self-inhibited, STOP (1.0) wins cleanly.
    b2[a_idx["STOP"]] = 1.0

    # Soft teacher skip (reduced from +2.0 to +0.45 so Advice-Dropout training
    # relies on state features rather than shortcut-copying build_order.py).
    for name, idx in a_idx.items():
        adv_col = f_idx.get(f"advice_{name}")
        if adv_col is not None:
            w3[adv_col, idx] = advice_weight

    # LoopedWSP working-memory self-inhibition registers (picked_<TOOL>):
    once_per_loop = (
        "EXPAND", "BUILD_REFINERY", "BUILD_FACTORY", "BUILD_STARPORT",
        "BUILD_ENGINEERING_BAY", "BUILD_ARMORY", "BUILD_BUNKER",
        "BUILD_MISSILE_TURRET", "SCAN", "SCAN_ARMY",
    )
    twice_per_loop = ("BUILD_SUPPLY", "BUILD_BARRACKS", "BUILD_PROXY_BARRACKS")
    for name in once_per_loop:
        p_col = f_idx.get(f"picked_{name}")
        if p_col is not None and name in a_idx:
            w3[p_col, a_idx[name]] = -6.0
    for name in twice_per_loop:
        p_col = f_idx.get(f"picked_{name}")
        if p_col is not None and name in a_idx:
            w3[p_col, a_idx[name]] = -2.2

    cursor = 0

    def add_gate(
        terms: Mapping[str, float],
        threshold: float,
        targets: Mapping[str, float],
        *,
        gain: float = 3.0,
    ) -> None:
        nonlocal cursor
        k = cursor
        cursor += 1
        for fname, coeff in terms.items():
            col = f_idx.get(fname)
            if col is not None:
                w1[col, k] = np.float32(gain * coeff)
        b1[k] = np.float32(-gain * threshold)
        for aname, alpha in targets.items():
            aid = a_idx.get(aname)
            if aid is not None:
                half = np.float32(0.5 * alpha)
                w2[k, aid] += half
                b2[aid] += half

    # Gate 0: First Supply Depot (~14 supply before first Barracks)
    add_gate(
        {"supply_used": 10.0, "barracks": -4.0, "barracks_pending": -4.0, "box_supply": -2.0},
        threshold=0.45,
        targets={"BUILD_SUPPLY": 4.0},
        gain=3.5,
    )
    # Gate 1: Predictive Supply Depot lookahead (production throughput vs remaining supply)
    add_gate(
        {"production_capacity": 0.65, "box_supply": -1.0},
        threshold=0.06,
        targets={"BUILD_SUPPLY": 3.8},
    )
    # Gate 2: Emergency Supply Block reaction (<= 2 supply left)
    add_gate(
        {"box_supply": -1.0},
        threshold=-0.11,
        targets={"BUILD_SUPPLY": 4.4},
        gain=4.0,
    )
    # Gate 3: Base Under Heavy Threat -> Army & Bunker priority
    add_gate(
        {"enemy_in_our_base": 1.0, "base_threat_supply": 0.5},
        threshold=1.05,
        targets={"TRAIN_MARINE": 3.5, "TRAIN_MARAUDER": 3.3, "TRAIN_TANK": 3.8, "BUILD_BUNKER": 2.5},
    )
    # Gate 4: Orbital Command morph as soon as Barracks is ready
    add_gate(
        {"barracks": 8.0},
        threshold=0.8,
        targets={"UPGRADE_ORBITAL": 3.6},
    )
    # Gate 5: Continuous SCV production up to full mineral+gas saturation
    add_gate(
        {"saturation_ratio": -1.0, "enemy_in_our_base": -0.6},
        threshold=-0.99,
        targets={"TRAIN_WORKER": 3.1},
        gain=3.5,
    )
    # Gate 6: MULE calldown when no cloak reserve required
    add_gate(
        {"cloak_tech_seen": -0.6},
        threshold=-0.4,
        targets={"CALL_MULE": 2.7},
    )
    # Gate 7: Emergency Scan against cloaked/burrowed threat
    add_gate(
        {"cloak_tech_seen": 1.0, "enemy_in_our_base": 1.0},
        threshold=1.5,
        targets={"SCAN": 3.9},
    )
    # Gate 8: Reaper-Safe First Marine before first Reactor against non-economic openings (<3:15)
    add_gate(
        {"marines": -35.0, "reads_economic": -2.0, "game_seconds": -2.0},
        threshold=-0.70,
        targets={"TRAIN_MARINE": 3.8, "BUILD_REACTOR": -3.5},
        gain=3.8,
    )
    # Gate 9: First Barracks & initial Refinery
    add_gate(
        {"barracks": -8.0, "barracks_pending": -3.0},
        threshold=-0.2,
        targets={"BUILD_BARRACKS": 3.4},
    )
    add_gate(
        {"barracks": 4.0, "box_vespene": -1.2},
        threshold=0.35,
        targets={"BUILD_REFINERY": 2.2},
    )
    # Gate 11: Fast Natural Expansion (strictly 1 base, >=19 supply, no rush)
    add_gate(
        {"supply_used": 6.0, "bases": -28.0, "bases_pending": -6.0, "rush_active": -3.0},
        threshold=-6.45,
        targets={"EXPAND": 3.1},
        gain=4.0,
    )
    # Gate 12: Macro Expansion when saturated or banking minerals
    add_gate(
        {"saturation_ratio": 1.0, "box_minerals": 0.7, "bases_pending": -3.0, "rush_active": -1.2, "enemy_in_our_base": -2.0},
        threshold=0.95,
        targets={"EXPAND": 2.9},
    )
    # Gate 13: Early Front Bunker (natural established or rush active)
    add_gate(
        {"bases": 2.0, "rush_active": 1.5, "bunkers": -3.5, "game_seconds": -1.2},
        threshold=0.85,
        targets={"BUILD_BUNKER": 2.3},
    )
    # Gate 14: Missile Turrets & E-Bay against cloak or air threat (higher than Tank/Expand!)
    add_gate(
        {"cloak_tech_seen": 1.5, "enemy_air": 2.5, "arch_air_control": 1.2},
        threshold=0.75,
        targets={"BUILD_ENGINEERING_BAY": 3.5, "BUILD_MISSILE_TURRET": 3.4},
    )
    # Gate 15: Bio Stimpack & Combat Shield tech priority
    add_gate(
        {"makes_mech": -1.5},
        threshold=-0.5,
        targets={"RESEARCH_STIMPACK": 3.6, "RESEARCH_COMBAT_SHIELD": 3.2, "RESEARCH_CONCUSSIVE": 2.2},
    )
    # Gate 16: Barracks Addon growth once first Marine is out
    add_gate(
        {"marines": 25.0, "rush_active": -2.0},
        threshold=0.4,
        targets={"BUILD_REACTOR": 2.4, "BUILD_TECHLAB": 2.3},
    )
    # Gate 17: Barracks scaling with bases & mineral bank
    add_gate(
        {"bases": 1.7, "box_minerals": 1.2, "barracks": -1.1, "barracks_pending": -0.9, "makes_mech": -3.0},
        threshold=0.85,
        targets={"BUILD_BARRACKS": 2.5},
    )
    # Gate 18: Engineering Bay & Infantry +1/+2/+3 Upgrades
    add_gate(
        {"bases": 2.0, "stimpack_done": 1.0, "engineering_bays": -2.2, "makes_mech": -2.5},
        threshold=1.6,
        targets={"BUILD_ENGINEERING_BAY": 2.4},
    )
    add_gate(
        {"engineering_bays": 2.0, "makes_mech": -1.5},
        threshold=0.8,
        targets={"RESEARCH_INFANTRY_WEAPONS": 3.0, "RESEARCH_INFANTRY_ARMOR": 2.8},
    )
    # Gate 19: Bio Factory -> Starport -> Armory tech chain
    add_gate(
        {"stimpack_done": 1.2, "bases": 2.0, "factories": -4.0},
        threshold=1.8,
        targets={"BUILD_FACTORY": 2.5},
    )
    add_gate(
        {"factories": 4.0, "starports": -2.5, "makes_mech": -1.5},
        threshold=0.8,
        targets={"BUILD_STARPORT": 2.6},
    )
    add_gate(
        {"infantry_weapons_level": 3.0, "makes_mech": 2.0, "factories": 2.0, "armories": -2.5},
        threshold=1.3,
        targets={"BUILD_ARMORY": 2.5},
    )
    # Gate 22: 3-Base High-Gas Overflow -> Siege Tank transition (prevents 1500+ gas float!)
    add_gate(
        {"bases": 1.2, "box_vespene": 1.5, "tanks": -0.8, "enemy_air": -1.8},
        threshold=2.05,
        targets={"BUILD_FACTORY": 2.7, "BUILD_FACTORY_TECHLAB": 2.9, "TRAIN_TANK": 3.2},
    )
    # Gate 23: Mech & Tank-Bio Factory production + Vehicle Upgrades
    add_gate(
        {"makes_mech": 1.2, "makes_tanks": 1.0},
        threshold=0.7,
        targets={
            "BUILD_FACTORY": 2.4, "BUILD_FACTORY_TECHLAB": 2.8,
            "TRAIN_TANK": 3.1, "TRAIN_THOR": 3.0, "TRAIN_HELLION": 2.0,
            "RESEARCH_VEHICLE_WEAPONS": 3.0, "RESEARCH_VEHICLE_ARMOR": 2.8,
        },
    )
    # Gate 24: Mech 3-Factory Standby Starport & Reactive Anti-Air Vikings
    add_gate(
        {"makes_mech": 1.0, "factories": 1.6, "tanks": 1.2, "starports": -4.0},
        threshold=2.0,
        targets={"BUILD_STARPORT": 2.7},
    )
    add_gate(
        {"enemy_air": 3.0, "enemy_viking_tech": 1.6, "arch_air_control": 1.8, "vikings": -1.2},
        threshold=0.45,
        targets={"BUILD_STARPORT": 2.8, "BUILD_STARPORT_REACTOR": 2.5, "TRAIN_VIKING": 3.6},
    )
    # Gate 26: Medivac healing support & Raven mobile anti-cloak detector
    add_gate(
        {"marines": 8.0, "medivacs": -6.0, "makes_mech": -3.0},
        threshold=0.8,
        targets={"TRAIN_MEDIVAC": 3.3},
    )
    add_gate(
        {"cloak_tech_seen": 2.0},
        threshold=1.0,
        targets={"BUILD_STARPORT": 3.2, "BUILD_STARPORT_TECHLAB": 3.2, "TRAIN_RAVEN": 3.5},
    )
    # Gate 28: Infantry mix (Anti-Armor Marauders + Continuous Marines)
    add_gate(
        {"enemy_armored": 2.5, "arch_mech_heavy": 1.5, "box_vespene": 0.6},
        threshold=0.45,
        targets={"TRAIN_MARAUDER": 2.7},
    )
    add_gate(
        {"makes_mech": -0.6},
        threshold=-0.4,
        targets={"TRAIN_MARINE": 2.0},
    )
    # Gate 30: Opening SCV Scout & Mid-Game Active Vision (Watchtowers / Map Scout)
    add_gate(
        {"game_seconds": 10.0},
        threshold=0.40,
        targets={"SCOUT": 2.3},
    )
    add_gate(
        {"marines": 10.0, "game_seconds": 2.0, "enemy_in_our_base": -5.0},
        threshold=1.6,
        targets={"HOLD_TOWER": 1.8, "SCOUT_MAP": 1.7},
    )

    # Remaining hidden neurons (cursor..hidden-1): small residual capacity for
    # Pro-Replay Distillation & TD(lambda) AWR fine-tuning.
    rem = hidden - cursor
    if rem > 0:
        w1[:, cursor:] = (rng.normal(size=(in_dim, rem)) * (0.08 / math.sqrt(in_dim))).astype(np.float32)

    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3}


def compile_wsp_strategy_heads(
    weights: Mapping[str, np.ndarray],
    features: Sequence[str],
    heads: Mapping[str, Sequence[str]],
) -> dict[str, np.ndarray]:
    """Program domain weights into newly added deciding heads (``tempo``, ``route``)
    directly from raw scout/archetype/winrate features in ``w3`` so they depend on
    situational game state even before multi-round RL."""
    out = {k: v.copy() for k, v in weights.items()}
    f_idx = {name: i for i, name in enumerate(features)}
    w3 = out["w3"]

    head_offset: dict[str, int] = {}
    at = 0
    for hname, opts in heads.items():
        head_offset[hname] = at
        at += len(opts)

    def link(fname: str, hname: str, opt_name: str, val: float) -> None:
        fi = f_idx.get(fname)
        if fi is None or hname not in head_offset:
            return
        opts = heads[hname]
        if opt_name in opts:
            w3[fi, head_offset[hname] + list(opts).index(opt_name)] += np.float32(val)

    # Tempo head: (rules, standard, greedy, all_in)
    if "tempo" in head_offset:
        t0 = head_offset["tempo"]
        opts = list(heads["tempo"])
        out["b2"][t0 + opts.index("standard")] += 0.9
        link("arch_economic", "tempo", "greedy", 1.1)
        link("against_zerg", "tempo", "greedy", 0.45)
        link("reads_economic", "tempo", "greedy", 0.65)
        link("rush_active", "tempo", "greedy", -1.8)
        link("arch_one_base_allin", "tempo", "greedy", -1.6)
        link("winrate_ema", "tempo", "all_in", 0.55)
        link("army_delta", "tempo", "all_in", 0.45)
        link("arch_tech_harass", "tempo", "all_in", 0.50)
        link("rule_tempo_standard", "tempo", "standard", 0.6)
        link("rule_tempo_greedy", "tempo", "greedy", 0.6)
        link("rule_tempo_all_in", "tempo", "all_in", 0.6)

    # Route head: (rules, direct, flank)
    if "route" in head_offset:
        r0 = head_offset["route"]
        opts = list(heads["route"])
        out["b2"][r0 + opts.index("direct")] += 0.4
        link("enemy_army_supply_known", "route", "flank", 1.2)
        link("enemy_bases", "route", "flank", 0.9)
        link("arch_mech_heavy", "route", "flank", 0.8)
        link("arch_two_base_timing", "route", "direct", 0.5)
        link("attacking", "route", "flank", 0.4)
        link("rule_route_direct", "route", "direct", 0.5)
        link("rule_route_flank", "route", "flank", 0.5)

    return out
