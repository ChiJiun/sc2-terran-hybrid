"""Micro training environment, built as a StarCraft II bot.

Design decision: inverted control
---------------------------------
python-sc2 drives an async event loop and calls ``on_step``; Gymnasium expects a
synchronous ``env.step(action)`` that the *caller* drives. Bridging the two means
running the game in another thread or process and passing observations over
queues, which adds a deadlock surface and makes every training bug look like a
hang.

So the control flow is inverted instead: this class *is* the environment and the
rollout collector. ``on_step`` encodes the observation, asks the policy for
actions, dispatches them, computes the reward for the previous transition, and
triggers a PPO update when the buffer is full. No threads, no queues, and a
crash produces a normal Python traceback.

Scenarios are created with the debug API on an empty map, so one game process
serves thousands of short episodes without the cost of loading a new map.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from bot.micro.actions import ACTION_DIM, legal_mask
from bot.micro.dispatcher import MicroDispatcher
from bot.micro.encoder import OBS_DIM, encode_group, health_fraction
from train.buffer import RolloutBuffer, Step
from train.mappo import MAPPO, MAPPOConfig
from train.reward import CombatSnapshot, RewardConfig, step_reward
from train.scenarios import Curriculum, Scenario, UnitGroup

ENEMY_PLAYER_ID = 2
ALLY_PLAYER_ID = 1


class MicroTrainerBot(BotAI):
    """Runs episodic combat scenarios and trains a MAPPO policy on them."""

    def __init__(
        self,
        agent: MAPPO,
        *,
        curriculum: Optional[Curriculum] = None,
        rollout_steps: int = 2048,
        reward_config: Optional[RewardConfig] = None,
        step_every: int = 4,
        seed: int = 0,
        on_update=None,
        on_episode=None,
    ):
        super().__init__()
        self.agent = agent
        self.curriculum = curriculum or Curriculum()
        self.buffer = RolloutBuffer(gamma=agent.cfg.gamma, lam=agent.cfg.gae_lambda)
        self.rollout_steps = rollout_steps
        self.reward_cfg = reward_config or RewardConfig()
        self.step_every = step_every
        self.rng = random.Random(seed)
        self.on_update = on_update
        self.on_episode = on_episode

        self.dispatcher: Optional[MicroDispatcher] = None
        self.episodes = 0
        self.episode_reward = 0.0
        self.reward_totals: dict = {
            "damage_dealt": 0.0, "damage_taken": 0.0, "kills": 0.0,
            "deaths": 0.0, "terminal": 0.0, "time": 0.0,
        }
        self._prev_snapshot: Optional[CombatSnapshot] = None
        self._pending: Optional[dict] = None
        self._episode_start_time = 0.0
        self._spawning = False
        self._centre: Optional[Point2] = None

    # ------------------------------------------------------------------

    async def on_start(self) -> None:
        self.dispatcher = MicroDispatcher(self)
        self._centre = self.game_info.map_center
        # Free resources and instant builds so scenario setup never stalls on
        # economy; this bot never mines anything.
        await self.client.debug_fast_build()
        # Reveal the map so enemy structures are visible to debug_kill_unit below.
        await self.client.debug_show_map()
        await self._reset_episode()

    async def on_step(self, iteration: int) -> None:
        if self._spawning:
            return
        if iteration % self.step_every != 0:
            return

        allies = self._own_army()
        enemies = self._enemy_army()
        now = float(self.time)
        timed_out = (now - self._episode_start_time) >= self.curriculum.current.max_seconds
        done = not allies or not enemies or timed_out

        snapshot = self._snapshot(allies, enemies)
        self._finish_pending(snapshot, done)

        if done:
            await self._end_episode(snapshot)
            return

        obs = encode_group(
            list(allies),
            list(allies),
            list(enemies),
            own_supply=float(len(allies)),
            enemy_supply=float(len(enemies)),
            engagement_seconds=now - self._episode_start_time,
        )
        masks = np.asarray(
            [
                legal_mask(
                    has_enemies=True,
                    can_stim=self.curriculum.current.allow_stim,
                    is_stimmed=False,
                    hp_fraction=health_fraction(u),
                )
                for u in allies
            ],
            dtype=bool,
        )
        action, log_prob, value = self.agent.select_actions(obs, masks)

        self.dispatcher.dispatch(list(allies), action.tolist(), enemies, rally_point=self._centre)

        # The reward for these actions is only known next step, so the transition
        # is held here and completed once the outcome is observed.
        self._pending = {
            "obs": obs,
            "mask": masks,
            "action": action,
            "log_prob": log_prob,
            "value": value,
            "tags": np.asarray([u.tag for u in allies], dtype=np.int64),
        }
        self._prev_snapshot = snapshot

        if self.buffer.num_transitions >= self.rollout_steps:
            self._learn()

    # ------------------------------------------------------------------
    # rollout bookkeeping
    # ------------------------------------------------------------------

    def _finish_pending(self, snapshot: CombatSnapshot, done: bool) -> None:
        if self._pending is None or self._prev_snapshot is None:
            return
        breakdown = step_reward(
            self._prev_snapshot, snapshot, config=self.reward_cfg, done=done
        )
        team_reward = breakdown.total
        self.episode_reward += team_reward

        # Accumulate the components so a suspicious training curve can be
        # attributed. Damage *taken* is the one to watch: if it stays at zero on a
        # stage whose enemies are supposed to fight back, the opponent is not
        # actually attacking and the stage is not testing what it claims to.
        self.reward_totals["damage_dealt"] += breakdown.damage_dealt
        self.reward_totals["damage_taken"] += breakdown.damage_taken
        self.reward_totals["kills"] += breakdown.kills
        self.reward_totals["deaths"] += breakdown.deaths
        self.reward_totals["terminal"] += breakdown.terminal
        self.reward_totals["time"] += breakdown.time

        p = self._pending
        n = len(p["tags"])
        self.buffer.add(
            Step(
                obs=p["obs"],
                mask=p["mask"],
                action=p["action"],
                log_prob=p["log_prob"],
                value=p["value"],
                # Shared team reward: micro outcomes are genuinely joint, and
                # crediting the unit that landed the last shot would reward
                # timing rather than positioning.
                reward=np.full(n, team_reward, dtype=np.float32),
                done=done,
                unit_tags=p["tags"],
            )
        )
        self._pending = None

    def _learn(self) -> None:
        batch = self.buffer.compute()
        stats = self.agent.update(batch)
        self.buffer.clear()
        # Surface the reward attribution alongside the losses, then reset so each
        # report covers only the most recent rollout.
        stats = dict(stats)
        for key, value in self.reward_totals.items():
            stats[f"r_{key}"] = value
            self.reward_totals[key] = 0.0
        if self.on_update:
            self.on_update(self.agent, stats, self.curriculum)

    # ------------------------------------------------------------------
    # episode lifecycle
    # ------------------------------------------------------------------

    async def _end_episode(self, snapshot: CombatSnapshot) -> None:
        won = snapshot.enemies_alive == 0 and snapshot.allies_alive > 0
        self.episodes += 1
        advanced = self.curriculum.record(won)
        if self.on_episode:
            self.on_episode(self.episodes, won, self.episode_reward, self.curriculum, advanced)
        await self._reset_episode()

    async def _reset_episode(self) -> None:
        """Clear the field and spawn the current stage.

        Guarded by ``_spawning`` because debug orders take a frame or two to take
        effect; stepping the policy in between would encode a half-built
        scenario and inject garbage into the buffer.
        """
        self._spawning = True
        try:
            await self._clear_field()
            await self._spawn(self.curriculum.current)
        finally:
            self._spawning = False
        self.episode_reward = 0.0
        self._prev_snapshot = None
        self._pending = None
        self._episode_start_time = float(self.time)

    async def _clear_field(self) -> None:
        """Remove the previous scenario. Structures are spared so both players keep a base and the game does not end mid-reset."""
        doomed = [
            u.tag
            for u in self.all_units
            if not u.is_structure
        ]
        if doomed:
            await self.client.debug_kill_unit(doomed)

    async def _spawn(self, scenario: Scenario) -> None:
        centre = self._centre or self.game_info.map_center
        offset = scenario.separation / 2.0
        commands = []
        for group in scenario.allies:
            commands += self._group_commands(
                group, Point2((centre.x - offset, centre.y)), ALLY_PLAYER_ID, scenario
            )
        for group in scenario.enemies:
            commands += self._group_commands(
                group, Point2((centre.x + offset, centre.y)), ENEMY_PLAYER_ID, scenario
            )
        if commands:
            await self.client.debug_create_unit(commands)

    def _group_commands(
        self, group: UnitGroup, anchor: Point2, player: int, scenario: Scenario
    ) -> list:
        count = group.count
        if scenario.randomize_counts:
            # +-1 unit, floored at one. Enough variation to prevent memorising a
            # single layout without changing what the stage is testing.
            count = max(1, count + self.rng.randint(-1, 1))
        unit_type = getattr(UnitTypeId, group.unit_type, None)
        if unit_type is None:
            return []
        commands = []
        for _ in range(count):
            jitter = Point2(
                (
                    anchor.x + self.rng.uniform(-group.spread, group.spread),
                    anchor.y + self.rng.uniform(-group.spread, group.spread),
                )
            )
            commands.append([unit_type, 1, jitter, player])
        return commands

    # ------------------------------------------------------------------
    # opponent
    # ------------------------------------------------------------------
    #
    # There is deliberately no opponent controller here. An earlier version
    # drove the enemy group with the scripted micro, which never worked:
    # StarCraft II only accepts orders for units the client owns, so every
    # command aimed at the enemy group was silently discarded by the engine while
    # the code cheerfully counted them as issued.
    #
    # The opponent is therefore the engine's own auto-acquire behaviour. Units
    # shoot whatever comes into range without being told to, which gives a fixed
    # and reproducible baseline -- more useful for an A/B comparison than a
    # smarter but noisier opponent would be. Scenario difficulty comes from
    # composition instead; see train/scenarios.py.

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _own_army(self):
        """Our scenario combat units."""
        return self.units.filter(
            lambda u: not u.is_structure
            and u.can_attack
           
        ).ready

    def _enemy_army(self):
        return self.enemy_units.filter(
            lambda u: not u.is_structure
        ).ready

    @staticmethod
    def _snapshot(allies, enemies) -> CombatSnapshot:
        return CombatSnapshot(
            ally_health={u.tag: float(u.health + u.shield) for u in allies},
            enemy_health={u.tag: float(u.health + u.shield) for u in enemies},
        )
