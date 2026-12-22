"""Reward shaping for micro training.

Kept pure and separate from the environment because reward bugs are the most
expensive kind: training still converges, the curves still look plausible, and
the agent confidently learns the wrong behaviour. A sign error here costs days
of Colab time before anyone notices. So it is a function of two snapshots, and
it is tested exhaustively offline.

Shaping rationale
-----------------
A pure win/loss signal is far too sparse for a few million steps, so damage is
the dense backbone. The coefficients encode three judgements:

* dealing damage is worth slightly more than avoiding it (1.5 vs 1.0), which
  pushes the agent toward trading rather than turtling;
* a kill is worth more than the damage that produced it, because a dead unit
  stops shooting -- this is what makes focus fire emerge instead of spreading
  damage evenly;
* a small per-step penalty stops the agent from farming a stalemate.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RewardConfig:
    """Coefficients for the shaped micro reward.

    Rebalanced after the first real training run. The original weights
    (``ally_died=-3``, ``loss=-20``) produced a reward that was 4-5x punishment:
    a rollout showed ``dealt=+25`` against ``deaths=-171`` and ``terminal=-100``.
    Early on the agent loses nearly every episode, so almost the entire gradient
    said "everything you did was bad" with no signal about *which* actions helped.

    The fix follows the SMAC convention of letting damage and kills dominate.
    Penalties are kept but shrunk, so that even inside a lost episode dealing
    more damage still improves the return -- which is the property that makes
    the early gradient informative. Unit preservation is then mostly learned
    indirectly: a dead unit deals no further damage, and its trajectory ends.
    """

    damage_dealt: float = 1.5
    damage_taken: float = -0.5
    enemy_killed: float = 5.0
    ally_died: float = -1.0
    win: float = 20.0
    loss: float = -20.0
    timeout: float = -20.0
    """Penalty for an episode that ends with both sides still alive.

    Equal to the loss penalty, and that is the whole point. An earlier version
    scored a timeout as neutral, reasoning that a draw is not a defeat. The agent
    found the loophole immediately: refusing to engage cost only the tiny time
    penalty (about -3.5 over an episode) whereas losing a fight cost about -14,
    so avoiding combat was strictly the better policy. It converged on doing
    nothing at all -- 180k steps of training with ``damage_dealt`` at exactly 0.0
    and entropy collapsing from 2.4 to 1.6.

    Failing to win a winnable fight is a failure. Scoring it as one removes the
    hiding place, and because damage and kills are still credited inside a lost
    episode, there remains a gradient toward fighting *better* rather than not
    fighting.
    """

    time_penalty: float = -0.02

    own_weight: float = 0.0
    """How much of the damage, kill and death terms a unit is paid for its *own*
    part in them rather than for the squad's; see ``unit_rewards``. Zero is the
    fully shared reward this module started with."""

    @property
    def scale(self) -> float:
        """Damage is normalised by this so coefficients stay O(1).

        Marine HP; using a constant rather than each unit's own max keeps the
        reward comparable across unit types -- 45 damage to a Marauder should be
        worth the same as 45 damage to a Marine.
        """
        return 45.0


@dataclass
class CombatSnapshot:
    """Aggregate health of both sides at one instant."""

    ally_health: dict = field(default_factory=dict)
    enemy_health: dict = field(default_factory=dict)
    ally_cooldown: dict = field(default_factory=dict)
    """Weapon cooldown per ally tag, in game frames. Only used to tell which
    units fired between two snapshots; may be left empty."""

    @property
    def ally_total(self) -> float:
        return float(sum(self.ally_health.values()))

    @property
    def enemy_total(self) -> float:
        return float(sum(self.enemy_health.values()))

    @property
    def allies_alive(self) -> int:
        return len(self.ally_health)

    @property
    def enemies_alive(self) -> int:
        return len(self.enemy_health)


@dataclass
class RewardBreakdown:
    """Per-component reward, so a suspicious curve can be attributed."""

    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    kills: float = 0.0
    deaths: float = 0.0
    terminal: float = 0.0
    time: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.damage_dealt
            + self.damage_taken
            + self.kills
            + self.deaths
            + self.terminal
            + self.time
        )


def step_reward(
    before: CombatSnapshot,
    after: CombatSnapshot,
    *,
    config: RewardConfig | None = None,
    done: bool = False,
) -> RewardBreakdown:
    """Team reward for the transition ``before -> after``.

    Damage is measured from the health of units present in *both* snapshots, and
    a unit that vanished is credited as a kill or a death. Counting a dead unit's
    remaining health as damage as well would double-count the killing blow,
    inflating the reward for finishing an already-doomed target.
    """
    cfg = config or RewardConfig()
    out = RewardBreakdown()

    dealt = _damage_between(before.enemy_health, after.enemy_health)
    taken = _damage_between(before.ally_health, after.ally_health)
    out.damage_dealt = cfg.damage_dealt * (dealt / cfg.scale)
    out.damage_taken = cfg.damage_taken * (taken / cfg.scale)

    killed = len(set(before.enemy_health) - set(after.enemy_health))
    died = len(set(before.ally_health) - set(after.ally_health))
    out.kills = cfg.enemy_killed * killed
    out.deaths = cfg.ally_died * died

    out.time = cfg.time_penalty

    if done:
        if after.enemies_alive == 0 and after.allies_alive > 0:
            out.terminal = cfg.win
        elif after.allies_alive == 0 and after.enemies_alive > 0:
            out.terminal = cfg.loss
        elif after.allies_alive > 0 and after.enemies_alive > 0:
            # Both sides still standing: the episode ran out of time. Penalised
            # as heavily as a loss, because otherwise refusing to engage is the
            # cheapest way to end an episode -- see RewardConfig.timeout.
            out.terminal = cfg.timeout
        # Mutual annihilation falls through at 0.0: both sides traded everything,
        # which is genuinely neither a win nor an avoidance strategy.
    return out


def _damage_between(before: dict, after: dict) -> float:
    """Health lost by units present in both snapshots. Never negative."""
    total = 0.0
    for tag, hp_before in before.items():
        hp_after = after.get(tag)
        if hp_after is None:
            continue  # died; credited as a kill/death instead
        delta = float(hp_before) - float(hp_after)
        if delta > 0.0:
            total += delta
    return total


def distribute(team_reward: float, unit_tags: list) -> dict:
    """Give every surviving unit the same team reward.

    Shared reward is the standard MAPPO setup and it is the right choice here:
    micro outcomes are genuinely joint. Attributing a kill to whichever unit
    landed the last shot would reward the unit that happened to fire last rather
    than the one that positioned well, which is the opposite of what we want.
    """
    if not unit_tags:
        return {}
    return {tag: float(team_reward) for tag in unit_tags}


def fired_between(before: CombatSnapshot, after: CombatSnapshot) -> set:
    """Tags of our units that fired a shot between the two snapshots.

    A weapon cooldown only counts down, so one that is higher than it was has
    been reset by a shot in between. With a decision every 8 frames and no
    cooldown in this squad shorter than 9, a unit fires at most once per step
    and every shot is seen.
    """
    out = set()
    for tag, cd_after in after.ally_cooldown.items():
        cd_before = before.ally_cooldown.get(tag)
        if cd_before is not None and float(cd_after) > float(cd_before) + 1e-6:
            out.add(tag)
    return out


def unit_rewards(
    before: CombatSnapshot,
    after: CombatSnapshot,
    team: RewardBreakdown,
    unit_tags,
    *,
    config: RewardConfig | None = None,
) -> list:
    """Reward for each unit that acted at ``before``, in the order of ``unit_tags``.

    With ``own_weight`` at zero every unit gets ``team.total``, the shared
    reward. Above zero, that fraction of the damage, kill and death terms is
    paid by responsibility instead:

    * damage dealt and kills are split among the units that fired this step
      (among the survivors when no shot was seen, e.g. a projectile in flight);
    * damage taken is the unit's own lost health;
    * the death penalty goes to the unit that died.

    A unit's own part is multiplied by the number of units acting, so it is on
    the scale of the squad's term it replaces, and the *mean* over the units is
    always exactly ``team.total`` -- which is what the rollout buffer hands a
    dead unit for the rest of the episode. The win/loss and time terms are never
    split: they are nobody's in particular.

    Why: with ten units sharing one number, a Marine that steps away from a
    Zealot and takes no hit changes its own reward by a tenth of what it saved,
    under the noise of what the other nine did. Its own health is a signal it
    fully controls.
    """
    cfg = config or RewardConfig()
    tags = [int(t) for t in unit_tags]
    n = len(tags)
    if n == 0:
        return []
    w = float(cfg.own_weight)
    if w <= 0.0:
        return [float(team.total)] * n

    alive = [t for t in tags if t in after.ally_health]
    shooters = fired_between(before, after) & set(tags)
    credited = shooters or set(alive) or set(tags)
    dealt_each = (team.damage_dealt + team.kills) / len(credited)

    splittable = team.damage_dealt + team.kills + team.damage_taken + team.deaths
    shared = team.terminal + team.time + (1.0 - w) * splittable
    out = []
    for tag in tags:
        own = dealt_each if tag in credited else 0.0
        if tag in after.ally_health:
            lost = float(before.ally_health.get(tag, 0.0)) - float(after.ally_health[tag])
            if lost > 0.0:
                own += cfg.damage_taken * (lost / cfg.scale)
        else:
            own += cfg.ally_died
        out.append(shared + w * n * own)
    return out
