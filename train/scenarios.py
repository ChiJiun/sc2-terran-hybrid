"""Combat scenarios and the curriculum that orders them.

Scenarios are plain data so the curriculum can be reasoned about and tested
without a game running. ``train/env.py`` turns one of these into units on a map
via the debug API.

Why a curriculum
----------------
Dropping a random policy straight into an even fight gives an almost pure
loss signal: it dies before it does anything worth reinforcing, and the gradient
is dominated by the death penalty. Starting against targets that cannot fight
back isolates "point at the enemy and shoot" as a learnable skill, and each
later stage adds exactly one new difficulty. With a few million steps of budget
this is the difference between converging and not.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UnitGroup:
    """A number of one unit type, and where to put them."""

    unit_type: str
    count: int
    spread: float = 3.0
    """Radius the group is scattered over. Zero would stack them on one point,
    which the engine resolves by shoving them apart anyway."""


@dataclass(frozen=True)
class Scenario:
    name: str
    allies: tuple[UnitGroup, ...]
    enemies: tuple[UnitGroup, ...]
    separation: float = 14.0
    """Starting distance between the two groups, in game units. Larger than
    weapon range so the agent has to close, which is part of the task."""

    max_seconds: float = 45.0
    allow_stim: bool = False
    randomize_counts: bool = False
    """Vary group sizes per episode, so the policy cannot memorise one layout."""

    @property
    def ally_count(self) -> int:
        return sum(g.count for g in self.allies)

    @property
    def enemy_count(self) -> int:
        return sum(g.count for g in self.enemies)

    @property
    def is_symmetric(self) -> bool:
        return self.ally_count == self.enemy_count


# ----------------------------------------------------------------------
# Curriculum stages
# ----------------------------------------------------------------------
#
# A note on the opponent, because two earlier assumptions here were wrong.
#
# First, there is no way to script the enemy group: StarCraft II only accepts
# orders for units you own, so the original ``_control_opponent`` issued commands
# that the engine silently discarded. Second, and cutting the other way, enemy
# units are never actually passive -- SC2 units auto-acquire and shoot anything
# that comes into range on their own. An early stage described as "static
# targets" was in fact a real firefight, which is why its win rate sat near 6%
# while the reward was dominated by death penalties.
#
# So difficulty is expressed purely through composition and numbers, against an
# opponent whose behaviour is the engine's default auto-attack. That is a fixed,
# reproducible baseline, which is what the A/B comparison needs.

EASY_ADVANTAGE = Scenario(
    name="easy_advantage",
    allies=(UnitGroup("MARINE", 8),),
    enemies=(UnitGroup("ZERGLING", 3),),
    separation=12.0,
    max_seconds=30.0,
    # Stage 1: winnable even with random micro, so the agent sees positive
    # returns early and the damage signal is not buried under losses.
)

MOVING_TARGETS = Scenario(
    name="moving_targets",
    allies=(UnitGroup("MARINE", 6),),
    enemies=(UnitGroup("ZERGLING", 4),),
    separation=14.0,
    max_seconds=35.0,
    # Stage 2: melee attackers, still at an advantage but a real fight. The jump
    # from stage 1 was originally 3 Zerglings straight to 6, and the win rate
    # collapsed from 100% to single digits and stayed there -- too large a step
    # for the agent to find any foothold. Four is the intermediate rung.
)

EVEN_FIGHT = Scenario(
    name="even_fight",
    allies=(UnitGroup("MARINE", 8), UnitGroup("MARAUDER", 2)),
    enemies=(UnitGroup("MARINE", 8), UnitGroup("MARAUDER", 2)),
    separation=16.0,
    max_seconds=45.0,
    allow_stim=True,
    randomize_counts=True,
    # Stage 3: mirror match with Stim. Closest to what the ladder bot meets.
)

SLIGHT_DISADVANTAGE = Scenario(
    name="slight_disadvantage",
    allies=(UnitGroup("MARINE", 8), UnitGroup("MARAUDER", 2)),
    enemies=(UnitGroup("MARINE", 9), UnitGroup("MARAUDER", 2)),
    separation=16.0,
    max_seconds=45.0,
    allow_stim=True,
    randomize_counts=True,
    # Stage 4: one extra Marine on the other side. The intermediate rung between
    # the mirror match and the 40% deficit below, added after the first full run.
    #
    # That run cleared even_fight at 1.09M steps and then spent 2M steps on
    # outnumbered at a 0-6% win rate. The failure was fast and total: policy
    # entropy fell from 1.0 to 0.17 within 40k steps of the promotion and never
    # recovered, i.e. the policy collapsed onto one losing behaviour because every
    # action it tried lost. Same shape as the stage-2 jump from 3 to 6 Zerglings
    # that moving_targets fixed -- a step too large to find a foothold on.
)

OUTNUMBERED = Scenario(
    name="outnumbered",
    allies=(UnitGroup("MARINE", 8), UnitGroup("MARAUDER", 2)),
    enemies=(UnitGroup("MARINE", 11), UnitGroup("MARAUDER", 3)),
    separation=16.0,
    max_seconds=45.0,
    allow_stim=True,
    randomize_counts=True,
    # Stage 5: losing on paper. Forces kiting and target priority.
)

CURRICULUM: tuple[Scenario, ...] = (
    EASY_ADVANTAGE,
    MOVING_TARGETS,
    EVEN_FIGHT,
    SLIGHT_DISADVANTAGE,
    OUTNUMBERED,
)

SCENARIOS: dict[str, Scenario] = {s.name: s for s in CURRICULUM}


# --------------------------------------------------------------------------
# Small-squad drills
# --------------------------------------------------------------------------
# Not rungs of the curriculum and not what the evaluation protocol measures.
# They exist for the learning signal: the reward is shared by the squad, so in a
# ten-unit fight one unit's decision moves the outcome by a tenth and is buried
# under what the other nine did. With four units it moves it by a quarter, and
# an episode costs less than half as many unit-steps. The policy is per-unit and
# its observation is egocentric, so what it learns here is the same function it
# runs in the large fights.

SQUAD_EVEN = Scenario(
    name="squad_even",
    allies=(UnitGroup("MARINE", 4),),
    enemies=(UnitGroup("MARINE", 4),),
    separation=14.0,
    max_seconds=40.0,
    allow_stim=True,
)

SQUAD_MIXED = Scenario(
    name="squad_mixed",
    allies=(UnitGroup("MARINE", 3), UnitGroup("MARAUDER", 1)),
    enemies=(UnitGroup("MARINE", 3), UnitGroup("MARAUDER", 1)),
    separation=14.0,
    max_seconds=40.0,
    allow_stim=True,
)

SQUAD_DOWN_ONE = Scenario(
    name="squad_down_one",
    allies=(UnitGroup("MARINE", 4),),
    enemies=(UnitGroup("MARINE", 5),),
    separation=14.0,
    max_seconds=40.0,
    allow_stim=True,
)

DRILLS: dict[str, Scenario] = {s.name: s for s in (SQUAD_EVEN, SQUAD_MIXED, SQUAD_DOWN_ONE)}


# --------------------------------------------------------------------------
# Match-ups against the other races
# --------------------------------------------------------------------------
# Everything above pits Marines and Marauders against Marines and Marauders (or
# a few Zerglings). In that fight "Stim, then shoot the nearest enemy" is close
# to all there is: both sides have the same range and speed, so stepping back
# only gives up shots. These exist to ask where that stops being true -- against
# melee units, which a stimmed Marine outruns, and against the common ranged
# units -- and to train on the answers.
#
# Our side is the same squad in every one, so a row of the results table reads
# as "this squad against that army". The enemy counts were set by measurement:
# attack-move should win somewhere around a third to a half of the time, which
# leaves room to see a policy do better or worse.

_SQUAD = (UnitGroup("MARINE", 8), UnitGroup("MARAUDER", 2))


def _matchup(name: str, *enemies: UnitGroup) -> Scenario:
    return Scenario(
        name=name,
        allies=_SQUAD,
        enemies=tuple(enemies),
        separation=16.0,
        max_seconds=45.0,
        allow_stim=True,
        randomize_counts=True,
    )


VS_ZERGLINGS = _matchup("vs_zerglings", UnitGroup("ZERGLING", 24, spread=4.0))
VS_BANELINGS = _matchup(
    "vs_banelings", UnitGroup("ZERGLING", 10, spread=4.0), UnitGroup("BANELING", 5)
)
VS_ZEALOTS = _matchup("vs_zealots", UnitGroup("ZEALOT", 6))
VS_ROACHES = _matchup("vs_roaches", UnitGroup("ROACH", 7))
VS_HYDRALISKS = _matchup("vs_hydralisks", UnitGroup("HYDRALISK", 6))
VS_STALKERS = _matchup("vs_stalkers", UnitGroup("STALKER", 6))

MATCHUPS: dict[str, Scenario] = {
    s.name: s
    for s in (VS_ZERGLINGS, VS_BANELINGS, VS_ZEALOTS, VS_ROACHES, VS_HYDRALISKS, VS_STALKERS)
}

_BIG_SQUAD = (UnitGroup("MARINE", 20, spread=4.0), UnitGroup("MARAUDER", 5, spread=4.0))


def _army(name: str, **enemies: int) -> Scenario:
    return Scenario(
        name=name,
        allies=_BIG_SQUAD,
        enemies=tuple(UnitGroup(unit, count, spread=4.0) for unit, count in enemies.items()),
        separation=16.0,
        max_seconds=45.0,
        allow_stim=True,
        randomize_counts=True,
    )


# Protoss armies as they stand in a real game, against a force of the size the
# bot attacks with. Counts were chosen so that the trained model of the time won
# about half: the squad scenarios above are too small to hold a Colossus.
PROTOSS_ARMIES: dict[str, Scenario] = {
    s.name: s
    for s in (
        _army("army_vs_gateway", ZEALOT=8, STALKER=7),
        _army("army_vs_colossi", COLOSSUS=2, ZEALOT=6, STALKER=4),
        _army("army_vs_many_colossi", COLOSSUS=3, ZEALOT=3, STALKER=2),
        _army("army_vs_immortals", IMMORTAL=2, ZEALOT=6, STALKER=6),
        _army("army_vs_robotics", COLOSSUS=1, IMMORTAL=1, ZEALOT=6, STALKER=5),
    )
}

ZERG_ARMIES: dict[str, Scenario] = {
    s.name: s
    for s in (
        _army("army_vs_ling_roach", ZERGLING=20, ROACH=8),
        _army("army_vs_ravagers", ROACH=9, RAVAGER=4),
    )
}

# Never trained on: whether what was learned carries over to armies not seen.
UNSEEN_ARMIES: dict[str, Scenario] = {
    s.name: s
    for s in (
        _army("army_vs_archons", ARCHON=2, ZEALOT=6, STALKER=2),
        _army("army_vs_roach_hydra", ROACH=9, HYDRALISK=7),
    )
}

# Stage 2: Multi-unit combat scenarios for unified ONNX micro (Vikings, Hellions,
# Hellbats, Thors alongside Marines/Marauders).
MULTI_UNIT: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario(
            name="vikings_vs_vikings",
            allies=(UnitGroup("VIKINGFIGHTER", 6, spread=3.5),),
            enemies=(UnitGroup("VIKINGFIGHTER", 6, spread=3.5),),
            separation=15.0,
            max_seconds=45.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="vikings_vs_mutas",
            allies=(UnitGroup("VIKINGFIGHTER", 6, spread=3.5),),
            enemies=(UnitGroup("MUTALISK", 7, spread=3.5),),
            separation=15.0,
            max_seconds=45.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="vikings_vs_colossi",
            allies=(UnitGroup("VIKINGFIGHTER", 6, spread=3.5),),
            enemies=(UnitGroup("COLOSSUS", 2, spread=3.0), UnitGroup("PHOENIX", 3, spread=3.5)),
            separation=15.0,
            max_seconds=45.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="vikings_vs_liberators",
            allies=(UnitGroup("VIKINGFIGHTER", 6, spread=3.5),),
            enemies=(UnitGroup("LIBERATOR", 4, spread=3.5), UnitGroup("VIKINGFIGHTER", 2, spread=3.0)),
            separation=15.0,
            max_seconds=45.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="vikings_vs_bc",
            allies=(UnitGroup("VIKINGFIGHTER", 8, spread=4.0),),
            enemies=(UnitGroup("BATTLECRUISER", 2, spread=3.0),),
            separation=15.0,
            max_seconds=50.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="hellions_vs_zerglings",
            allies=(UnitGroup("HELLION", 6, spread=3.5),),
            enemies=(UnitGroup("ZERGLING", 22, spread=4.0),),
            separation=14.0,
            max_seconds=45.0,
            allow_stim=False,
            randomize_counts=True,
        ),
        Scenario(
            name="mech_mixed_fight",
            allies=(
                UnitGroup("HELLIONTANK", 4, spread=3.0),
                UnitGroup("THOR", 2, spread=3.5),
                UnitGroup("VIKINGFIGHTER", 4, spread=3.5),
            ),
            enemies=(
                UnitGroup("COLOSSUS", 2, spread=3.0),
                UnitGroup("ZEALOT", 8, spread=4.0),
                UnitGroup("STALKER", 4, spread=3.5),
            ),
            separation=16.0,
            max_seconds=50.0,
            allow_stim=False,
            randomize_counts=True,
        ),
    )
}

MELEE_MATCHUPS = ("vs_zerglings", "vs_banelings", "vs_zealots")
"""The match-ups whose enemies have to touch us to hurt us."""


def all_scenarios() -> dict[str, Scenario]:
    """Every scenario that can be asked for by name."""
    return {**SCENARIOS, **DRILLS, **MATCHUPS, **PROTOSS_ARMIES, **ZERG_ARMIES, **UNSEEN_ARMIES, **MULTI_UNIT}


def stages_by_name(names) -> tuple[Scenario, ...]:
    """Build a stage list from scenario names; a name may appear more than once.

    Repeating a name is how a mix is weighted: with replay reaching back over
    the whole list, every entry is drawn equally often.
    """
    known = all_scenarios()
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown scenario(s) {unknown}; choose from {sorted(known)}")
    return tuple(known[n] for n in names)


@dataclass
class CurriculumConfig:
    promote_win_rate: float = 0.7
    """Advance once the agent clears this over the evaluation window."""

    window: int = 50
    """Episodes considered. Small enough to react, large enough that a lucky run
    of five games cannot promote a policy that is not ready."""

    min_episodes_per_stage: int = 100
    """Floor on time spent per stage; prevents an early lucky streak from
    skipping a skill the later stages assume."""

    replay_prob: float = 0.0
    """Chance that an episode is drawn from an already-cleared stage instead of
    the current one. Zero keeps the original strictly-sequential curriculum.

    Without replay the final stage is *all* the policy trains on for the rest of
    the run, and the final stage is the one it is meant to be losing. The model
    that comes out is then a specialist in a fight the ladder bot should not be
    taking, and has had hundreds of thousands of steps to forget the even fight
    it will actually meet. Replayed episodes never count towards promotion.
    """

    replay_depth: int = 2
    """How many stages back replay reaches. The earliest stages (Marines against
    a handful of Zerglings) teach nothing once cleared, so they are not replayed."""


class Curriculum:
    """Tracks progress and decides when to advance a stage."""

    def __init__(
        self,
        stages: tuple[Scenario, ...] = CURRICULUM,
        config: CurriculumConfig | None = None,
    ):
        if not stages:
            raise ValueError("a curriculum needs at least one stage")
        self.stages = stages
        self.cfg = config or CurriculumConfig()
        self.index = 0
        self.episodes_in_stage = 0
        self._results: list[bool] = []

    @property
    def current(self) -> Scenario:
        return self.stages[self.index]

    @property
    def finished(self) -> bool:
        """True once the final stage has been cleared."""
        return self.index >= len(self.stages) - 1 and self._cleared()

    @property
    def recent_win_rate(self) -> float:
        if not self._results:
            return 0.0
        window = self._results[-self.cfg.window :]
        return sum(window) / len(window)

    def sample(self, rng) -> tuple[int, Scenario]:
        """Stage index and scenario for the next episode.

        Usually the current stage; with ``replay_prob`` one of the previous
        ``replay_depth`` stages. The index is returned so the caller can tell a
        replayed episode apart and keep it out of the promotion window.
        """
        lowest = max(0, self.index - self.cfg.replay_depth)
        if self.index > lowest and rng.random() < self.cfg.replay_prob:
            i = rng.randrange(lowest, self.index)
            return i, self.stages[i]
        return self.index, self.stages[self.index]

    def record(self, won: bool) -> bool:
        """Log an episode result. Returns True if the stage advanced."""
        self.episodes_in_stage += 1
        self._results.append(bool(won))
        if self._cleared() and self.index < len(self.stages) - 1:
            self.index += 1
            self.episodes_in_stage = 0
            self._results.clear()
            return True
        return False

    def _cleared(self) -> bool:
        if self.episodes_in_stage < self.cfg.min_episodes_per_stage:
            return False
        if len(self._results) < self.cfg.window:
            return False
        return self.recent_win_rate >= self.cfg.promote_win_rate

    def state_dict(self) -> dict:
        return {
            "index": self.index,
            "episodes_in_stage": self.episodes_in_stage,
            "results": list(self._results),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore after a Colab disconnect, so a resumed run does not
        restart the curriculum from stage one."""
        self.index = int(state.get("index", 0))
        self.episodes_in_stage = int(state.get("episodes_in_stage", 0))
        self._results = [bool(x) for x in state.get("results", [])]
