"""Micro scenarios in the real game engine: the base for training and evaluation.

Design decision: inverted control
---------------------------------
python-sc2 drives an async event loop and calls ``on_step``; Gymnasium expects a
synchronous ``env.step(action)`` that the *caller* drives. Bridging the two means
running the game in another thread or process and passing observations over
queues, which adds a deadlock surface and makes every training bug look like a
hang. So the control flow is inverted instead: the bot *is* the environment.
``ScenarioBot`` owns the episode lifecycle and calls four small hooks; the
trainer and the evaluator are subclasses that fill them in.

What this file got wrong before, and why it mattered
-----------------------------------------------------
Each of these was measured in the running game, not inferred from the code. The
first three together mean the win rates logged by every run before this rewrite
described the built-in AI's mood more than the policy.

* **The enemy was not passive.** Scenario enemies were spawned for player 2,
  which is the built-in AI the game requires as an opponent. It adopts any unit
  it is given: a probe watched spawned Marines walk from the scenario back to
  the AI's base within seconds. Fights happened only when the AI felt like it,
  and whole stretches of a run show our units taking zero damage while farming
  kill reward on its workers until the episode timed out. Enemies are now
  spawned for player 3 -- an empty slot with no AI behind it -- and given their
  one order (attack-move, or nothing) by us through ``debug_control_enemy``.
* **Everything on the map counted as the scenario.** Any enemy unit anywhere,
  including the AI's freshly built workers, kept an episode from ending in a
  win. Scenario units are now identified by owner.
* **Each game opened with a phantom episode.** Debug orders land a frame late,
  so the first step saw the starting workers and no enemy, scored an instant
  "win", and respawned on top of the first spawn. Episodes now start only once
  the spawn is confirmed.
* **Stim was a no-op.** Stimpack was never researched in the training game, so
  the STIM action did nothing for three full runs while the mask advertised it
  as legal. It is now researched for real at game start.
* **The policy decided every 16 game frames; the ladder bot decides every 8.**
  ``step_every=4`` multiplied python-sc2's own default ``game_step`` of 4. That
  is slower than a Marine's weapon cooldown, so stutter-stepping could not be
  expressed, and three out of four observations were fetched and thrown away.
* **Fights always faced east**, and RETREAT walked towards the enemy; see
  ``train/episode.py``.
"""

from __future__ import annotations

import random
import traceback
from typing import Optional, Sequence

import numpy as np
from sc2.bot_ai import BotAI
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from bot.micro.actions import group_masks
from bot.micro.dispatcher import MicroDispatcher
from bot.micro.encoder import army_supply, encode_group
from train.buffer import RolloutBuffer, Step
from train.episode import EpisodeResult, EpisodeSpec, sample_episode
from train.reward import CombatSnapshot, RewardBreakdown, RewardConfig, step_reward, unit_rewards
from train.scenarios import Curriculum

SCENARIO_ENEMY_OWNER = 3
"""Player slot the scenario's enemies belong to.

Slot 1 is us and slot 2 is the built-in AI. Slot 3 exists on the map (Flat64 has
four start locations) but nobody occupies it, so its units are hostile to us and
controlled by nothing but the engine's auto-acquire -- and by us, once
``debug_control_enemy`` is on.
"""

DECISION_FRAMES = 8
"""Game frames between decisions. Matches the ladder bot, which runs micro every
``MICRO_EVERY_N_STEPS`` (2) steps of python-sc2's default ``game_step`` (4)."""

SETUP_GAME_STEP = 32
"""Coarse stepping while Stimpack researches; nothing needs to react then."""

SETUP_TIMEOUT_SECONDS = 400.0
SPAWN_WAIT_STEPS = 12
REATTACK_FRAMES = 96
"""Game frames between re-issuing the enemy's attack-move (about 4 s), whatever
the decision interval, so that intervals can be compared. One order
at spawn is not enough: a group that reaches its destination without finding
anyone goes idle, and a kiting policy would then be rewarded for being lost."""

PLACEHOLDER_STRUCTURE = UnitTypeId.SUPPLYDEPOT
PLACEHOLDER_SETBACK = 8.0  # how far behind its base the placeholder goes
# The built-in AI lowers the depot at once, which changes its unit type. Both
# forms are the placeholder. Treating the lowered one as "some other structure"
# had the environment kill it at the first reset; games only carried on because
# the AI tends to have a half-built depot of its own by then, which stood close
# enough to the arena to be shot -- at which point the game ended in "Victory".
PLACEHOLDER_TYPES = frozenset({UnitTypeId.SUPPLYDEPOT, UnitTypeId.SUPPLYDEPOTLOWERED})
"""The one building the built-in AI is left with; see ``_neuter_opponent``."""


class ScenarioBot(BotAI):
    """Runs combat episodes back to back in one game.

    Subclasses implement ``next_episode`` and ``decide`` and may override
    ``on_transition``, ``on_episode_end`` and ``after_decision``.
    """

    def __init__(
        self,
        *,
        decision_frames: int = DECISION_FRAMES,
        reward_config: Optional[RewardConfig] = None,
    ):
        super().__init__()
        self.decision_frames = int(decision_frames)
        self.reward_cfg = reward_config or RewardConfig()

        self.dispatcher: Optional[MicroDispatcher] = None
        self.episodes = 0
        self.spawn_failures = 0
        self.episode_reward = 0.0
        self.finished = False

        self._phase = "setup"
        self._spec: Optional[EpisodeSpec] = None
        self._prev_snapshot: Optional[CombatSnapshot] = None
        self._transition: Optional[tuple] = None  # (before, after) of the step being rewarded
        self._episode_start_time = 0.0
        self._decisions = 0
        self._spawn_wait = 0
        self._centre: Optional[Point2] = None
        self._barracks_attempts = 0
        self._placeholder_requested = False
        self._placeholder_warned = False

    # ------------------------------------------------------------------
    # hooks
    # ------------------------------------------------------------------

    def next_episode(self) -> Optional[EpisodeSpec]:
        """The next episode to run, or None to leave the game."""
        raise NotImplementedError

    def decide(self, obs: np.ndarray, masks: np.ndarray, allies, enemies) -> Sequence[int]:
        """One action id per row of ``obs``."""
        raise NotImplementedError

    def on_transition(self, breakdown: RewardBreakdown, done: bool) -> None:
        """Reward for the previous decision, now that its outcome is visible."""

    def on_episode_end(self, result: EpisodeResult) -> None:
        pass

    def after_decision(self) -> None:
        pass

    # ------------------------------------------------------------------
    # game loop
    # ------------------------------------------------------------------

    async def on_start(self) -> None:
        self.dispatcher = MicroDispatcher(self)
        self._centre = self.game_info.map_center
        # Reveal the map so the built-in AI's units can be seen and cleared, and
        # take control of enemy units so slot 3 can be given its one order.
        await self.client.debug_show_map()
        await self.client.debug_control_enemy()
        self._phase = "setup"
        self.client.game_step = SETUP_GAME_STEP
        # Pays for the Tech Lab and the research. It also pays the built-in AI,
        # and that turns out to be load-bearing: left with a depot and its
        # starting 50 minerals it concedes on the spot, with the cheat's 5000 it
        # stays in the game.
        await self.client.debug_all_resources()
        await self._create_barracks()

    async def on_step(self, iteration: int) -> None:
        # python-sc2 catches any Exception raised here, logs it, resigns the
        # game and returns normally -- so a bug in the environment would show up
        # as an endless series of short games rather than as a failure. Turn it
        # into something that actually stops the process.
        try:
            await self._step()
        except Exception:
            traceback.print_exc()
            raise SystemExit(3)

    async def _step(self) -> None:
        if self._phase == "done":
            return
        if self._phase == "setup":
            await self._setup_step()
            return
        if self._phase == "reset":
            await self._begin_episode()
            return
        if self._phase == "spawn":
            if not self._spawn_ready():
                self._spawn_wait += 1
                if self._spawn_wait > SPAWN_WAIT_STEPS:
                    # Never observed, but a short spawn must not become an
                    # episode: it would be scored, and it is not the scenario.
                    self.spawn_failures += 1
                    await self._respawn()
                return
            self._start_episode()
        await self._run_step()

    # ------------------------------------------------------------------
    # setup: research Stimpack for real
    # ------------------------------------------------------------------

    async def _create_barracks(self) -> None:
        # A few offsets, because a debug-created structure on an unbuildable
        # spot is silently dropped and the start location varies per game.
        distance = (9.0, 12.0, 7.0, 14.0)[self._barracks_attempts % 4]
        self._barracks_attempts += 1
        position = self.start_location.towards(self._centre, distance)
        await self.client.debug_create_unit([[UnitTypeId.BARRACKS, 1, position, self.player_id]])

    async def _setup_step(self) -> None:
        if self.time > SETUP_TIMEOUT_SECONDS:
            raise RuntimeError("scenario setup did not finish; see train/env.py")
        if not await self._neuter_opponent():
            return
        if UpgradeId.STIMPACK in self.state.upgrades:
            self.client.game_step = self.decision_frames
            self._phase = "reset"
            return
        labs = self.structures(UnitTypeId.BARRACKSTECHLAB).ready
        if labs:
            if labs.first.is_idle:
                labs.first(AbilityId.BARRACKSTECHLABRESEARCH_STIMPACK)
            return
        barracks = self.structures(UnitTypeId.BARRACKS).ready
        if barracks:
            if barracks.first.is_idle and not self.structures(UnitTypeId.BARRACKSTECHLAB):
                barracks.first.build(UnitTypeId.BARRACKSTECHLAB)
        elif not self.structures(UnitTypeId.BARRACKS) and self.time > 3.0 * self._barracks_attempts:
            await self._create_barracks()

    async def _neuter_opponent(self) -> bool:
        """Reduce the built-in AI to a single supply depot. True once done.

        The game needs a second player to exist and ends the moment that player
        has no structures, but nothing says the structure has to be useful. A
        lone depot cannot train a worker, so the AI has no economy, no army and
        nothing to decide -- which matters twice over: nothing of its can wander
        into a scenario, and the cheat that pays for our Stimpack research also
        hands *it* 5000 minerals, which it would otherwise spend on a base.
        """
        placeholders = [s for s in self.enemy_structures if s.type_id in PLACEHOLDER_TYPES]
        others = [s for s in self.enemy_structures if s.type_id not in PLACEHOLDER_TYPES]
        if placeholders:
            doomed = [s.tag for s in others] + [u.tag for u in self.enemy_units]
            if doomed:
                await self.client.debug_kill_unit(doomed)
            return not others
        if others and not self._placeholder_requested:
            self._placeholder_requested = True
            # Behind its base, away from the arena. It used to stand 8 towards
            # the centre, which is where a squad retreating in that direction
            # ends up: idle Marines shot the depot, the game ended in "Victory"
            # mid-episode, and the worker spent the next 100 seconds starting a
            # new one.
            base = others[0].position
            spot = await self.find_placement(
                PLACEHOLDER_STRUCTURE,
                near=base.towards(self._centre, -PLACEHOLDER_SETBACK),
                max_distance=8,
                placement_step=1,
            )
            if spot is None:
                spot = base.towards(self._centre, 8.0)
            opponent = 3 - self.player_id
            await self.client.debug_create_unit([[PLACEHOLDER_STRUCTURE, 1, spot, opponent]])
        return False

    # ------------------------------------------------------------------
    # episode lifecycle
    # ------------------------------------------------------------------

    async def _begin_episode(self) -> None:
        spec = self.next_episode()
        if spec is None:
            self._phase = "done"
            self.finished = True
            await self.client.leave()
            return
        self._spec = spec
        await self._respawn()

    async def _respawn(self) -> None:
        await self._clear_field()
        await self._spawn(self._spec)
        self._phase = "spawn"
        self._spawn_wait = 0

    async def _clear_field(self) -> None:
        """Remove the previous episode's units.

        Also removes anything the built-in AI owns beyond its placeholder depot.
        After ``_neuter_opponent`` there should be nothing, so this is a guard
        rather than a mechanism.
        """
        doomed = [u.tag for u in self.units]
        doomed += [u.tag for u in self.enemy_units]
        doomed += [s.tag for s in self.enemy_structures if s.type_id not in PLACEHOLDER_TYPES]
        if doomed:
            await self.client.debug_kill_unit(doomed)
        self._watch_placeholder()

    def _watch_placeholder(self) -> None:
        """Say so, once, if the structure keeping the game alive is in trouble.

        When it dies the game ends in "Victory" and the process has to start a
        new one, which costs about 100 seconds and is otherwise only visible as
        a drop in throughput.
        """
        if self._placeholder_warned:
            return
        holders = [s for s in self.enemy_structures if s.type_id in PLACEHOLDER_TYPES]
        # The AI usually leaves a second, half-built depot of its own next to
        # its base; that one may die. What matters is that one intact depot is
        # left, and ours stands well away from the arena.
        if not any(s.health >= s.health_max for s in holders):
            self._placeholder_warned = True
            detail = ", ".join(
                f"{s.type_id.name} hp {s.health:.0f}/{s.health_max:.0f} at "
                f"({s.position.x:.1f}, {s.position.y:.1f})"
                for s in holders
            )
            print(
                f"placeholder watch: {detail or 'gone'} | game time {self.time:.0f}s "
                f"centre ({self._centre.x:.1f}, {self._centre.y:.1f}) episodes {self.episodes}",
                flush=True,
            )

    async def _spawn(self, spec: EpisodeSpec) -> None:
        cx, cy = self._centre.x, self._centre.y
        commands = []
        for owner, placements in (
            (self.player_id, spec.allies),
            (SCENARIO_ENEMY_OWNER, spec.enemies),
        ):
            for p in placements:
                unit_type = getattr(UnitTypeId, p.unit_type)
                commands.append([unit_type, 1, Point2((cx + p.dx, cy + p.dy)), owner])
        await self.client.debug_create_unit(commands)

    def _spawn_ready(self) -> bool:
        return (
            len(self._own_army()) == len(self._spec.allies)
            and len(self._enemy_army()) == len(self._spec.enemies)
        )

    def _start_episode(self) -> None:
        self._phase = "run"
        self._prev_snapshot = None
        self._episode_start_time = float(self.time)
        self._decisions = 0
        self.episode_reward = 0.0
        self._allies_start = len(self._spec.allies)
        self._enemies_start = len(self._spec.enemies)

    async def _run_step(self) -> None:
        spec = self._spec
        allies = self._own_army()
        enemies = self._enemy_army()
        elapsed = float(self.time) - self._episode_start_time
        timed_out = elapsed >= spec.scenario.max_seconds
        done = not allies or not enemies or timed_out

        snapshot = self._snapshot(allies, enemies)
        if self._prev_snapshot is not None:
            breakdown = step_reward(
                self._prev_snapshot, snapshot, config=self.reward_cfg, done=done
            )
            self.episode_reward += breakdown.total
            self._transition = (self._prev_snapshot, snapshot)
            self.on_transition(breakdown, done)

        if done:
            self.episodes += 1
            self.on_episode_end(
                EpisodeResult(
                    scenario=spec.scenario.name,
                    stage_index=spec.stage_index,
                    won=bool(not enemies and allies),
                    timed_out=bool(timed_out and allies and enemies),
                    seconds=elapsed,
                    allies_start=self._allies_start,
                    enemies_start=self._enemies_start,
                    allies_left=len(allies),
                    enemies_left=len(enemies),
                    reward=self.episode_reward,
                    stim=spec.stim,
                    enemy_attacks=spec.enemy_attacks,
                )
            )
            await self._begin_episode()
            return

        ally_list = list(allies)
        enemy_list = list(enemies)
        obs = encode_group(
            ally_list,
            ally_list,
            enemy_list,
            own_supply=army_supply(ally_list),
            enemy_supply=army_supply(enemy_list),
            engagement_seconds=elapsed,
        )
        masks = np.asarray(group_masks(ally_list, can_stim=spec.stim), dtype=bool)
        actions = self.decide(obs, masks, ally_list, enemy_list)

        rx, ry = spec.rally_offset
        rally = Point2((self._centre.x + rx, self._centre.y + ry))
        self.dispatcher.dispatch(ally_list, list(actions), enemy_list, rally_point=rally)

        if spec.enemy_attacks and self._decisions % max(1, REATTACK_FRAMES // self.decision_frames) == 0:
            target = allies.center
            for foe in enemy_list:
                foe.attack(target)

        self._prev_snapshot = snapshot
        self._decisions += 1
        self.after_decision()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _own_army(self):
        """Our scenario units. Nothing else of ours is mobile: the starting
        workers die in the first reset and no production is ever queued."""
        return self.units

    def _enemy_army(self):
        """The scenario's enemies -- by owner, so that whatever the built-in AI
        has standing around its base is neither observed nor required dead."""
        return self.enemy_units.filter(lambda u: u.owner_id == SCENARIO_ENEMY_OWNER)

    @staticmethod
    def _snapshot(allies, enemies) -> CombatSnapshot:
        return CombatSnapshot(
            ally_health={u.tag: float(u.health + u.shield) for u in allies},
            enemy_health={u.tag: float(u.health + u.shield) for u in enemies},
            ally_cooldown={u.tag: float(u.weapon_cooldown) for u in allies},
        )


class MicroTrainerBot(ScenarioBot):
    """Collects rollouts for a MAPPO agent, and by default trains it in place.

    With ``sync`` set the bot only collects: each full rollout is handed to
    ``sync(batch, episodes, reward_totals)``, which is expected to return once
    the agent's weights and the curriculum have been brought up to date. That is
    how the parallel trainer runs several games against one learner.
    """

    def __init__(
        self,
        agent,
        *,
        curriculum: Optional[Curriculum] = None,
        rollout_steps: int = 2048,
        reward_config: Optional[RewardConfig] = None,
        decision_frames: int = DECISION_FRAMES,
        seed: int = 0,
        on_update=None,
        on_episode=None,
        sync=None,
        rotate: bool = True,
        stim_prob: float = 0.5,
        attack_prob: float = 0.7,
    ):
        super().__init__(decision_frames=decision_frames, reward_config=reward_config)
        self.agent = agent
        self.curriculum = curriculum or Curriculum()
        self.buffer = RolloutBuffer(gamma=agent.cfg.gamma, lam=agent.cfg.gae_lambda)
        self.rollout_steps = rollout_steps
        self.rng = random.Random(seed)
        self.on_update = on_update
        self.on_episode = on_episode
        self.sync = sync
        self.rotate = rotate
        self.stim_prob = stim_prob
        self.attack_prob = attack_prob

        self.reward_totals: dict = {
            "damage_dealt": 0.0, "damage_taken": 0.0, "kills": 0.0,
            "deaths": 0.0, "terminal": 0.0, "time": 0.0,
        }
        self._pending: Optional[dict] = None
        self._episode_log: list[EpisodeResult] = []

    # ------------------------------------------------------------------

    def next_episode(self) -> Optional[EpisodeSpec]:
        index, scenario = self.curriculum.sample(self.rng)
        return sample_episode(
            scenario,
            self.rng,
            stage_index=index,
            rotate=self.rotate,
            stim_prob=self.stim_prob,
            attack_prob=self.attack_prob,
        )

    def decide(self, obs, masks, allies, enemies):
        action, log_prob, value = self.agent.select_actions(obs, masks)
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
        return action.tolist()

    def on_transition(self, breakdown: RewardBreakdown, done: bool) -> None:
        p = self._pending
        if p is None:
            return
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

        self.buffer.add(
            Step(
                obs=p["obs"],
                mask=p["mask"],
                action=p["action"],
                log_prob=p["log_prob"],
                value=p["value"],
                # The squad's reward, shared -- or, with ``own_weight`` set,
                # partly paid by each unit's own part in it. Either way the
                # mean over the units is the squad's reward.
                reward=np.asarray(
                    unit_rewards(*self._transition, breakdown, p["tags"], config=self.reward_cfg),
                    dtype=np.float32,
                ),
                done=done,
                unit_tags=p["tags"],
            )
        )
        self._pending = None

    def on_episode_end(self, result: EpisodeResult) -> None:
        if self.sync is not None:
            self._episode_log.append(result)
            return
        # Replayed episodes of an earlier stage do not count towards promotion.
        advanced = False
        if result.stage_index == self.curriculum.index:
            advanced = self.curriculum.record(result.won)
        if self.on_episode:
            self.on_episode(self.episodes, result.won, result.reward, self.curriculum, advanced)

    def after_decision(self) -> None:
        if self.buffer.num_transitions >= self.rollout_steps:
            self._learn()

    # ------------------------------------------------------------------

    def _learn(self) -> None:
        # The rollout is cut mid-episode. The decision just taken has not been
        # rewarded yet and is not in the buffer, but the critic has already
        # valued its state -- which is exactly the bootstrap value the units
        # still alive need. Without it every cut-off trajectory was scored as if
        # the episode had ended there with nothing more to come.
        last_values: dict = {}
        if self._pending is not None:
            last_values = {
                int(tag): float(v)
                for tag, v in zip(self._pending["tags"], self._pending["value"])
            }
        batch = self.buffer.compute(last_values)
        self.buffer.clear()
        totals = dict(self.reward_totals)
        for key in self.reward_totals:
            self.reward_totals[key] = 0.0

        if self.sync is not None:
            episodes, self._episode_log = self._episode_log, []
            self.sync(batch, episodes, totals)
            return

        stats = dict(self.agent.update(batch))
        for key, value in totals.items():
            stats[f"r_{key}"] = value
        if self.on_update:
            self.on_update(self.agent, stats, self.curriculum)
