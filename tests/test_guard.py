"""One broken step must not lose the game, and must not go unnoticed either."""

import asyncio

import pytest

from bot.common.guard import StepGuard


def boom():
    raise ValueError("boom")


def test_a_failure_is_counted_and_the_game_goes_on(capsys):
    guard = StepGuard()
    for _ in range(5):
        with guard("macro"):
            boom()
    assert guard.failures["macro"] == 5
    assert guard.summary() == "macro=5"
    assert capsys.readouterr().out.count("GUARD: macro") == StepGuard.MAX_REPORTS


def test_a_strict_guard_lets_the_failure_through():
    guard = StepGuard(strict=True)
    with pytest.raises(ValueError):
        with guard("macro"):
            boom()
    assert guard.failures["macro"] == 1


def test_a_fatal_failure_is_never_swallowed():
    guard = StepGuard(fatal=lambda exc: isinstance(exc, ValueError))
    with pytest.raises(ValueError):
        with guard("macro"):
            boom()


@pytest.fixture
def bot():
    pytest.importorskip("sc2")
    from bot.hybrid_bot import TerranHybridBot

    class Stub:
        def __init__(self):
            self.calls = []
            self.snapshot_error = None

        def snapshot(self):
            self.calls.append("snapshot")
            raise self.snapshot_error

        def upkeep(self):
            self.calls.append("upkeep")

        async def mine(self):
            self.calls.append("mine")

        def hurry_miners(self):
            pass

        def fill_refineries(self):
            pass

    made = TerranHybridBot(micro_mode="scripted")
    made.executor = Stub()
    made.dispatcher = object()
    made.workers_sent = 0

    async def distribute_workers():
        made.workers_sent += 1

    made.distribute_workers = distribute_workers
    return made


def test_mining_goes_on_when_the_state_cannot_be_read(bot):
    bot.executor.snapshot_error = KeyError("a unit nobody has met")
    asyncio.run(bot.on_step(0))
    assert bot.executor.calls == ["snapshot", "mine"]
    assert bot.workers_sent == 1
    assert bot.guard.failures == {"macro": 1}


def test_a_broken_fight_step_is_survived(bot):
    bot._state = object()  # nothing _run_micro can work with
    asyncio.run(bot.on_step(1))
    assert bot.guard.failures == {"micro": 1}


def test_a_lost_connection_ends_the_game(bot):
    from sc2.protocol import ConnectionAlreadyClosedError

    bot.executor.snapshot_error = ConnectionAlreadyClosedError("gone")
    with pytest.raises(ConnectionAlreadyClosedError):
        asyncio.run(bot.on_step(0))


def test_a_refused_request_does_not_end_the_game(bot):
    from sc2.protocol import ProtocolError

    bot.executor.snapshot_error = ProtocolError("['Invalid unit tag']")
    asyncio.run(bot.on_step(0))
    assert bot.guard.failures == {"macro": 1}


def test_evaluation_still_sees_the_failure():
    pytest.importorskip("sc2")
    from evaluation import arena

    source = open(arena.__file__, encoding="utf-8").read()
    assert "self.guard.strict = True" in source
