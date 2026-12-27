"""Download recent replays of the strongest AI Arena bots, through the site's own data API.

    python scripts/download_aiarena_replays.py --out replays/aiarena

The API wants the token of an AI Arena account (https://aiarena.net/profile/token/).
It is asked for when the script starts, not shown and never written anywhere.
Run it again to go on where it stopped: what is there already is skipped.
See https://aiarena.net/wiki/data-api/ .
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://aiarena.net/api/"
PAUSE_SECONDS = 5.0
"""Between two requests to the site, as its robots.txt asks for."""
MAX_REPLAY_BYTES = 20_000_000
WINDOW = 100
"""Results asked for at a time, by match number."""


class Site:
    def __init__(self, token: str, pause: float = PAUSE_SECONDS):
        self._token, self._pause, self._next = token, pause, 0.0

    def ask(self, endpoint: str, **query) -> list[dict]:
        """The ``results`` of one page of the API."""
        time.sleep(max(0.0, self._next - time.monotonic()))
        url = f"{API}{endpoint}/?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, headers={
            "Authorization": f"Token {self._token}", "User-Agent": "sc2-replay-download"})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return json.load(answer)["results"]
        finally:
            self._next = time.monotonic() + self._pause

    def fetch(self, url: str) -> bytes:
        """A replay from the storage behind the site, which must not get the token."""
        if urllib.parse.urlsplit(url).scheme != "https":
            raise ValueError("not an https link")
        with urllib.request.urlopen(url, timeout=60) as answer:
            data = answer.read(MAX_REPLAY_BYTES + 1)
        if len(data) > MAX_REPLAY_BYTES or not data.startswith(b"MPQ"):
            raise ValueError("not a replay")
        return data


def windows(matches: list[int]) -> list[tuple[int, int]]:
    """Ranges of at most ``WINDOW`` match numbers that cover all of them."""
    out: list[tuple[int, int]] = []
    for m in sorted(matches, reverse=True):
        if not out or m < out[-1][0]:
            out.append((m - WINDOW + 1, m))
    return out


def file_name(match: int, bots: list[str]) -> str:
    return "_".join([str(match), *(re.sub(r"[^A-Za-z0-9.-]+", "-", b)[:40] for b in bots)]) + ".SC2Replay"


def download(site: Site, out: Path, *, competition: int, top: int, each: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    have = {int(p.name.split("_")[0]) for p in out.glob("*.SC2Replay") if p.name.split("_")[0].isdigit()}
    ranked = site.ask("competition-participations", competition=competition, active="true", ordering="-elo", limit=top)
    print(f"{len(ranked)} bots, rating {ranked[0]['elo']} to {ranked[-1]['elo']}" if ranked else "no bots found", flush=True)
    players: dict[int, list[int]] = {}
    for rank, entry in enumerate(ranked, 1):
        for row in site.ask("match-participations", bot=entry["bot"], ordering="-match", limit=each):
            if row.get("result") in ("win", "loss", "tie"):
                players.setdefault(row["match"], []).append(entry["bot"])
        print(f"bot {rank}/{len(ranked)}: {len(players)} games so far", flush=True)
    wanted = {m for m in players if m not in have}
    print(f"{len(wanted)} to download, {len(players) - len(wanted)} already there", flush=True)
    saved = 0
    for low, high in windows(list(wanted)):
        for row in site.ask("results", min_match=low, max_match=high, limit=WINDOW):
            if row["match"] not in wanted or not row.get("replay_file"):
                continue
            bots = [str(row.get(k) or "") for k in ("bot1_name", "bot2_name")]
            try:
                data = site.fetch(row["replay_file"])
            except (ValueError, OSError) as exc:
                print(f"match {row['match']}: skipped, {type(exc).__name__}", flush=True)
                continue
            (out / file_name(row["match"], [b for b in bots if b])).write_bytes(data)
            saved += 1
            if saved % 10 == 0:
                print(f"{saved} saved", flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("replays/aiarena"))
    parser.add_argument("--competition", type=int, default=38, help="the number in the competition's address")
    parser.add_argument("--top", type=int, default=20, help="how many bots, best rated first")
    parser.add_argument("--each", type=int, default=30, help="latest games of each")
    args = parser.parse_args()
    token = getpass.getpass("AI Arena API token (not shown): ").strip()
    if not token:
        raise SystemExit("No token given.")
    try:
        saved = download(Site(token), args.out, competition=args.competition, top=args.top, each=args.each)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"The site answered {exc.code} {exc.reason}." + (" Is the token right?" if exc.code in (401, 403) else ""))
    print(f"Done: {saved} new replays in {args.out.resolve()}")


if __name__ == "__main__":
    main()
