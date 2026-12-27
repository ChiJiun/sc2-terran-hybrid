"""Giving up: only when it is over, and only after it has been for a while."""

import asyncio
import os
from pathlib import Path

import pytest

from bot.macro.surrender import FROM_SECONDS, GG_SECONDS, LASTING_SECONDS, Surrender, hopeless


def test_a_small_army_early_on_or_a_big_one_far_behind_is_not_the_end():
    assert not hopeless(FROM_SECONDS - 1, 20, 0, 60)
    assert not hopeless(900, 150, 10, 100), "an economy that can rebuild"
    assert not hopeless(900, 70, 30, 100), "still an army"
    assert not hopeless(900, 70, 0, 10), "no enemy army known that could end it"


def test_an_even_fight_is_not_given_up():
    assert not hopeless(900, 30, 12, 20)
    assert hopeless(900, 30, 10, 20)


def test_the_bigger_army_never_gives_up():
    assert not hopeless(900, 30, 28, 0)
    assert not hopeless(900, 30, 28, 20)


def test_almost_nothing_left_or_overrun_is():
    assert hopeless(900, 30, 5, 20)
    assert hopeless(900, 10, 0, 0), "nothing left, whoever did it is out of sight"
    assert hopeless(900, 70, 15, 100)


def test_it_says_gg_only_when_it_lasts_and_leaves_a_moment_later():
    s = Surrender()
    assert s.update(900, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS - 1, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS, 30, 5, 80) == "gg"
    assert s.update(900 + LASTING_SECONDS + 1, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS + GG_SECONDS, 30, 5, 80) == "leave"


def test_a_recovery_starts_the_clock_again():
    s = Surrender()
    s.update(900, 30, 5, 80)
    assert s.update(930, 60, 40, 80) is None
    assert s.update(900 + LASTING_SECONDS, 30, 5, 80) is None


class _Client:
    """The game as python-sc2 shows it: no replay for a player who has left."""

    def __init__(self, broken=False):
        self.left = False
        self.broken = broken

    async def save_replay(self, path):
        from sc2.protocol import ProtocolError

        if self.left or self.broken:
            raise ProtocolError(["Not in a game"])
        Path(path).write_bytes(b"up to the gg")

    async def leave(self):
        self.left = True

    async def _execute(self, **request):
        """The winner's side has closed this game too."""
        raise ConnectionResetError("Cannot write to closing transport")


@pytest.fixture
def leave(monkeypatch):
    pytest.importorskip("sc2")
    from bot import hybrid_bot

    monkeypatch.setattr(hybrid_bot, "LEAVE_SECONDS", 0.0)

    def run(client):
        bot = hybrid_bot.TerranHybridBot(micro_mode="scripted")
        bot.client = client
        asyncio.run(bot._leave_game())
        assert client.left
        return client

    return run


def test_the_replay_can_still_be_saved_after_giving_up(leave, tmp_path):
    replay = tmp_path / "game.SC2Replay"
    replay.write_bytes(b"an older game")
    os.utime(replay, (1, 1))
    client = leave(_Client())
    asyncio.run(client.save_replay(str(replay)))  # what python-sc2 does next
    assert replay.read_bytes() == b"up to the gg"


def test_the_winners_replay_is_kept(leave, tmp_path):
    replay = tmp_path / "game.SC2Replay"
    client = leave(_Client())
    replay.write_bytes(b"the whole game")
    asyncio.run(client.save_replay(str(replay)))
    assert replay.read_bytes() == b"the whole game"


def test_a_game_closed_by_the_winner_ends_like_one_that_is_over(leave):
    """The errors python-sc2 expects at that point, and no others."""
    from sc2.protocol import ConnectionAlreadyClosedError

    client = leave(_Client())
    with pytest.raises(ConnectionAlreadyClosedError):
        asyncio.run(client._execute(observation=1))
    with pytest.raises(ConnectionResetError):
        asyncio.run(client._execute(quit=1))


def test_no_replay_is_no_reason_to_stay(leave, tmp_path):
    client = leave(_Client(broken=True))
    asyncio.run(client.save_replay(str(tmp_path / "game.SC2Replay")))
    assert not list(tmp_path.iterdir())


def test_only_a_game_that_asks_for_it_can_be_given_up():
    """The ladder and the measurements build the bot without the option."""
    pytest.importorskip("sc2")
    from bot.hybrid_bot import TerranHybridBot

    assert TerranHybridBot(micro_mode="scripted").surrender is None
    assert TerranHybridBot(micro_mode="scripted", surrenders=True).surrender is not None
