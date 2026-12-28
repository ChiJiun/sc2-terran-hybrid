"""Units in a fight are asked more often than all else."""

import asyncio
from types import SimpleNamespace

import pytest


@pytest.fixture
def bot():
    pytest.importorskip("sc2")
    from bot.hybrid_bot import TerranHybridBot

    made = TerranHybridBot(micro_mode="scripted")
    made.executor = made.dispatcher = object()
    made.realtime = False
    made.client = SimpleNamespace(game_step=4)
    made.state = SimpleNamespace(game_loop=0)
    made.log = []

    async def step(iteration):
        made.log.append(("step", made.state.game_loop, iteration))

    made._step = step
    made._keep_crafting = lambda: made.log.append(("fight", made.state.game_loop))
    return made


def play(bot, frames):
    iteration = 0
    while bot.state.game_loop < frames:
        asyncio.run(bot.on_step(iteration))
        iteration += 1
        bot.state.game_loop += bot.client.game_step


def test_without_a_fight_nothing_changes(bot):
    bot.fight_frames = 1
    play(bot, 12)
    assert bot.log == [("step", 0, 0), ("step", 4, 1), ("step", 8, 2)]


def test_in_a_fight_the_rest_keeps_its_rhythm(bot):
    bot.fight_frames, bot._crafting = 1, {7}
    play(bot, 8)
    assert [e for e in bot.log if e[0] == "step"] == [("step", 0, 0), ("step", 4, 1)]
    assert [e[1] for e in bot.log if e[0] == "fight"] == [1, 2, 3, 5, 6, 7]


def test_the_model_is_asked_again_only_for_those_still_in_the_fight(bot):
    def at(tag, x):
        return SimpleNamespace(tag=tag, position=SimpleNamespace(x=x, y=0.0))

    class Units(list):
        def tags_in(self, tags):
            return Units(u for u in self if u.tag in tags)

    near, gone, never = at(1, 0.0), at(2, 80.0), at(3, 1.0)
    enemy = at(9, 4.0)
    bot.units, bot._threats = Units([near, gone, never]), lambda: [enemy]
    bot._rally_point = lambda: None
    bot._decide = lambda units, enemies, state, support: [0] * len(units)
    asked = []
    bot.dispatcher = SimpleNamespace(
        dispatch=lambda units, actions, enemies, rally_point: asked.append((units, enemies)))
    bot._keep_fighting(None)
    assert not asked
    bot._micro_units = {1, 2}
    bot._keep_fighting(None)
    assert asked == [([near], [enemy])]


def test_an_uneven_number_of_frames_does_not_overshoot(bot):
    bot.fight_frames, bot._crafting = 3, {7}
    play(bot, 8)
    assert bot.log == [("step", 0, 0), ("fight", 3), ("step", 4, 1), ("fight", 7)]
