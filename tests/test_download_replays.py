"""The AI Arena downloader, against a made-up site."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "download_aiarena_replays", Path(__file__).parents[1] / "scripts" / "download_aiarena_replays.py")
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)


class FakeSite:
    def __init__(self):
        self.fetched = []

    def ask(self, endpoint, **q):
        if endpoint == "competition-participations":
            return [{"bot": 7, "elo": 2000}, {"bot": 8, "elo": 1900}][:q["limit"]]
        if endpoint == "match-participations":
            return [{"match": m, "result": r} for m, r in ((500, "win"), (320, "loss"), (900 + q["bot"], "none"))]
        rows = [{"match": m, "replay_file": f"https://x/{m}", "bot1_name": "A b/..", "bot2_name": "C"} for m in (500, 499, 320)]
        return [r for r in rows if q["min_match"] <= r["match"] <= q["max_match"]]

    def fetch(self, url):
        self.fetched.append(url)
        return b"MPQ" + url.encode()


def test_it_downloads_each_game_of_the_top_bots_once_and_goes_on_later(tmp_path):
    site = FakeSite()
    assert dl.download(site, tmp_path, competition=38, top=2, each=30) == 2
    assert sorted(site.fetched) == ["https://x/320", "https://x/500"]
    assert (tmp_path / "500_A-b-.._C.SC2Replay").exists()
    assert dl.download(site, tmp_path, competition=38, top=2, each=30) == 0


def test_windows_cover_every_match_without_overlap():
    matches = [1000, 950, 901, 900, 10]
    spans = dl.windows(matches)
    assert all(any(a <= m <= b for a, b in spans) for m in matches)
    assert len(spans) == 3 and all(b - a + 1 == dl.WINDOW for a, b in spans)


def test_only_https_links_are_fetched():
    with pytest.raises(ValueError):
        dl.Site("t").fetch("file:///etc/passwd")
