"""One episode of a scenario, as plain data.

``train/env.py`` needs the game to run, so nothing in it can be tested offline.
Everything about an episode that is *not* the game -- how many units, where they
stand, which way the fight faces, whether Stim is available, how the enemy
behaves -- is decided here instead, by a pure function of a scenario and a
random generator. That makes the layout reproducible from a seed, which is what
lets the evaluation protocol hand every policy the same hundred fights.

Why the fight is rotated
------------------------
The original environment always put our units west of the enemy. The
observation is egocentric, so nothing stops a policy from learning "walk east"
instead of "walk towards the enemy" -- the two are indistinguishable on that
layout and only one of them works on the ladder. Each episode therefore picks a
random axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from train.scenarios import Scenario

RETREAT_DISTANCE = 10.0
"""How far behind our own spawn the RETREAT action's rally point sits.

It used to be the map centre -- which is midway between the two groups, so
"retreat" walked *towards* the enemy. On the ladder the rally point is near our
own base, i.e. away from the fight, and this reproduces that.
"""


@dataclass(frozen=True)
class Placement:
    unit_type: str
    dx: float
    dy: float
    """Offset from the map centre, in game units."""


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything needed to spawn and run one episode."""

    scenario: Scenario
    stage_index: int
    allies: tuple[Placement, ...]
    enemies: tuple[Placement, ...]
    angle: float
    """Direction from our group to the enemy group, radians."""

    stim: bool
    """Stimpack is researched and legal this episode."""

    enemy_attacks: bool
    """True: the enemy group attack-moves at ours. False: it holds its ground
    and only fights what comes into range."""

    @property
    def direction(self) -> tuple[float, float]:
        return math.cos(self.angle), math.sin(self.angle)

    @property
    def ally_anchor(self) -> tuple[float, float]:
        ux, uy = self.direction
        half = self.scenario.separation / 2.0
        return -half * ux, -half * uy

    @property
    def enemy_anchor(self) -> tuple[float, float]:
        ux, uy = self.direction
        half = self.scenario.separation / 2.0
        return half * ux, half * uy

    @property
    def rally_offset(self) -> tuple[float, float]:
        """Where RETREAT sends a unit: behind our spawn, away from the enemy."""
        ux, uy = self.direction
        back = self.scenario.separation / 2.0 + RETREAT_DISTANCE
        return -back * ux, -back * uy


def sample_episode(
    scenario: Scenario,
    rng,
    *,
    stage_index: int = 0,
    rotate: bool = True,
    stim_prob: float = 1.0,
    attack_prob: float = 1.0,
) -> EpisodeSpec:
    """Draw one concrete episode of ``scenario`` from ``rng``.

    ``stim_prob`` applies only to scenarios that allow Stim at all, and
    ``attack_prob`` is the chance the enemy attack-moves rather than holds.
    Training mixes both so the policy meets a ladder game's early minutes (no
    Stim yet) as well as its later ones; evaluation pins them to 0 or 1.
    """
    angle = rng.uniform(0.0, 2.0 * math.pi) if rotate else 0.0
    ux, uy = math.cos(angle), math.sin(angle)
    half = scenario.separation / 2.0

    def place(groups, sign: float) -> tuple[Placement, ...]:
        out = []
        for group in groups:
            count = group.count
            if scenario.randomize_counts:
                # +-1 unit, floored at one. Enough variation to prevent
                # memorising a single layout without changing what the stage
                # is testing.
                count = max(1, count + rng.randint(-1, 1))
            for _ in range(count):
                out.append(
                    Placement(
                        group.unit_type,
                        sign * half * ux + rng.uniform(-group.spread, group.spread),
                        sign * half * uy + rng.uniform(-group.spread, group.spread),
                    )
                )
        return tuple(out)

    allies = place(scenario.allies, -1.0)
    enemies = place(scenario.enemies, +1.0)
    # Drawn unconditionally so the random stream -- and with it every later
    # episode's layout -- does not depend on the scenario's flags.
    stim_roll = rng.random()
    attack_roll = rng.random()
    return EpisodeSpec(
        scenario=scenario,
        stage_index=stage_index,
        allies=allies,
        enemies=enemies,
        angle=angle,
        stim=bool(scenario.allow_stim) and stim_roll < stim_prob,
        enemy_attacks=attack_roll < attack_prob,
    )


@dataclass(frozen=True)
class EpisodeResult:
    """How one episode ended."""

    scenario: str
    stage_index: int
    won: bool
    timed_out: bool
    seconds: float
    allies_start: int
    enemies_start: int
    allies_left: int
    enemies_left: int
    reward: float = 0.0
    stim: bool = False
    enemy_attacks: bool = True

    @property
    def outcome(self) -> str:
        if self.won:
            return "win"
        if self.timed_out:
            return "timeout"
        if self.allies_left == 0 and self.enemies_left == 0:
            return "draw"
        return "loss"
