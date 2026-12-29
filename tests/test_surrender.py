"""Giving up: only when it is over, and only after it has been for a while."""

import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

from bot.macro.strategy import FEATURES
from bot.macro.surrender import FROM_SECONDS, GG_SECONDS, LASTING_SECONDS, Surrender, hopeless
from bot.macro.winrate import WinRate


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


def told(chance: float, limit: float = 0.05):
    n = len(FEATURES)
    odds = np.log(chance / (1 - chance))
    return WinRate({"w1": np.zeros((n, 1)), "b1": np.zeros(1), "w2": np.zeros((1, 1)), "b2": np.array([odds])}, limit)


def test_the_win_rate_and_the_rule_have_to_agree():
    x = np.zeros(len(FEATURES))
    both = Surrender(told(0.01))
    assert [both.update(900 + t, 20, 0, 60, x) for t in (0, LASTING_SECONDS)] == [None, "gg"]
    hope = Surrender(told(0.2))
    assert [hope.update(900 + t, 20, 0, 60, x) for t in (0, LASTING_SECONDS)] == [None, None]
    much_left = Surrender(told(0.01))
    assert [much_left.update(900 + t, 150, 20, 60, x) for t in (0, LASTING_SECONDS)] == [None, None]


@pytest.mark.parametrize("weights", [{"w2": np.zeros((3, 1))}, {"b2": np.array([np.nan])}])
def test_a_broken_model_fails_when_it_is_loaded(weights, tmp_path):
    model = told(0.5)
    model.weights.update(weights)
    model.save(str(tmp_path / "broken.npz"))
    with pytest.raises(ValueError):
        WinRate.load(str(tmp_path / "broken.npz"))


def test_the_model_does_not_give_up_early_or_with_an_army_near_theirs():
    x = np.zeros(len(FEATURES))
    s = Surrender(told(0.01))
    assert [s.update(t, 20, 0, 60, x) for t in (FROM_SECONDS - 99, FROM_SECONDS - 1)] == [None, None]
    assert [s.update(900 + t, 90, 40, 60, x) for t in (0, LASTING_SECONDS)] == [None, None]


def test_the_shipped_model_loads():
    model = WinRate.load(str(Path(__file__).resolve().parents[1] / "models" / "winrate.npz"))
    assert 0.0 < model.give_up_below <= 0.05


def test_utterly_crushed_fast_tracks_surrender():
    from bot.macro.surrender import CRUSHED_SECONDS

    x = np.zeros(len(FEATURES))
    s = Surrender(told(0.01))
    assert s.update(900, 15, 2, 80, x) is None
    assert s.update(900 + CRUSHED_SECONDS, 15, 2, 80, x) == "gg"


def test_dead_economy_or_high_worker_overrun_surrenders_without_waiting_for_supply_80():
    x = np.zeros(len(FEATURES))
    # 55 workers + 15 army (70->90 total supply) vs 80 enemy army: overrun even above 80 supply.
    s_overrun = Surrender(told(0.01))
    assert s_overrun.update(900, 95, 15, 80, x, workers=60) is None
    assert s_overrun.update(900 + LASTING_SECONDS, 95, 15, 80, x, workers=60) == "gg"

    # Mech stalemate with dead economy: 10 workers, 30 army vs 60 enemy army after 8 min.
    s_broke = Surrender(told(0.01))
    assert s_broke.update(600, 40, 30, 60, x, workers=10) is None
    assert s_broke.update(600 + LASTING_SECONDS, 40, 30, 60, x, workers=10) == "gg"

    # Fast-train halves wait duration.
    s_train = Surrender(told(0.01), fast_train=True)
    assert s_train.update(600, 40, 30, 60, x, workers=10) is None
    assert s_train.update(600 + LASTING_SECONDS * 0.5, 40, 30, 60, x, workers=10) == "gg"
