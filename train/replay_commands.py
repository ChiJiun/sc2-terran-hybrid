"""Extract named Terran commands (macro, tactical, and micro) from SC2 replays.

Uses ``sc2reader`` to decode ``replay.game.events`` offline across SC2 patches
(2019-2024 pro packs and 4.10 AI Arena replays) without launching the game.
Player names are never read, printed, or written to disk.

    python -m train.replay_commands summary /home/user/sc2/pro_replays/2021_IEM_Katowice/*.zip --limit 50
"""

from __future__ import annotations

import argparse
import io
import statistics
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from bot.macro.build_order import Intent

# Direct mapping from sc2reader ability names to our Macro Toolbox intents.
ABILITY_TO_INTENT: dict[str, Intent] = {
    "TrainSCV": Intent.TRAIN_WORKER,
    "TrainMarine": Intent.TRAIN_MARINE,
    "TrainMarauder": Intent.TRAIN_MARAUDER,
    "TrainMedivac": Intent.TRAIN_MEDIVAC,
    "TrainViking": Intent.TRAIN_VIKING,
    "TrainRaven": Intent.TRAIN_RAVEN,
    "BuildSiegeTank": Intent.TRAIN_TANK,
    "TrainHellion": Intent.TRAIN_HELLION,
    "TrainThor": Intent.TRAIN_THOR,
    "BuildSupplyDepot": Intent.BUILD_SUPPLY,
    "BuildBarracks": Intent.BUILD_BARRACKS,
    "BuildRefinery": Intent.BUILD_REFINERY,
    "BuildFactory": Intent.BUILD_FACTORY,
    "BuildStarport": Intent.BUILD_STARPORT,
    "BuildEngineeringBay": Intent.BUILD_ENGINEERING_BAY,
    "BuildArmory": Intent.BUILD_ARMORY,
    "BuildBunker": Intent.BUILD_BUNKER,
    "BuildMissileTurret": Intent.BUILD_MISSILE_TURRET,
    "BuildCommandCenter": Intent.EXPAND,
    "UpgradeToOrbitalCommand": Intent.UPGRADE_ORBITAL,
    "BuildBarracksTechLab": Intent.BUILD_TECHLAB,
    "BuildBarracksReactor": Intent.BUILD_REACTOR,
    "BuildFactoryTechLab": Intent.BUILD_FACTORY_TECHLAB,
    "BuildFactoryReactor": Intent.BUILD_FACTORY_REACTOR,
    "BuildStarportTechLab": Intent.BUILD_STARPORT_TECHLAB,
    "BuildStarportReactor": Intent.BUILD_STARPORT_REACTOR,
    "ResearchStimpack": Intent.RESEARCH_STIMPACK,
    "ResearchCombatShield": Intent.RESEARCH_COMBAT_SHIELD,
    "ResearchConcussiveShells": Intent.RESEARCH_CONCUSSIVE,
    "ResearchTerranInfantryWeaponsLevel1": Intent.RESEARCH_INFANTRY_WEAPONS,
    "ResearchTerranInfantryWeaponsLevel2": Intent.RESEARCH_INFANTRY_WEAPONS,
    "ResearchTerranInfantryWeaponsLevel3": Intent.RESEARCH_INFANTRY_WEAPONS,
    "ResearchTerranInfantryArmorLevel1": Intent.RESEARCH_INFANTRY_ARMOR,
    "ResearchTerranInfantryArmorLevel2": Intent.RESEARCH_INFANTRY_ARMOR,
    "ResearchTerranInfantryArmorLevel3": Intent.RESEARCH_INFANTRY_ARMOR,
    "ResearchTerranVehicleWeaponsLevel1": Intent.RESEARCH_VEHICLE_WEAPONS,
    "ResearchTerranVehicleWeaponsLevel2": Intent.RESEARCH_VEHICLE_WEAPONS,
    "ResearchTerranVehicleWeaponsLevel3": Intent.RESEARCH_VEHICLE_WEAPONS,
    "ResearchTerranVehicleAndShipPlatingLevel1": Intent.RESEARCH_VEHICLE_ARMOR,
    "ResearchTerranVehicleAndShipPlatingLevel2": Intent.RESEARCH_VEHICLE_ARMOR,
    "ResearchTerranVehicleAndShipPlatingLevel3": Intent.RESEARCH_VEHICLE_ARMOR,
    "CalldownMULE": Intent.CALL_MULE,
    "ScannerSweep": Intent.SCAN,
}

TACTICAL_ABILITIES: frozenset[str] = frozenset({
    "UseStimpack",
    "StimpackMarauder",
    "MedivacSpeedBoost",
    "LoadMedivac",
    "UnloadTargetMedivac",
    "UnloadAllAtMedivac",
    "SiegeMode",
    "TankMode",
    "ScannerSweep",
    "CalldownMULE",
    "BuildAutoTurret",
    "InterferenceMatrix",
    "AntiArmorMissile",
    "LowerSupplyDepot",
    "RaiseSupplyDepot",
    "LiftBarracks",
    "LiftFactory",
    "LiftStarport",
    "LandBarracks",
    "LandFactory",
    "LandStarport",
    "YamatoGun",
    "TacticalJump",
    "EMP",
    "Snipe",
    "CloakBanshee",
    "BurrowWidowMine",
    "LiberatorAGMode",
    "LiberatorAAMode",
})

MICRO_ABILITIES: frozenset[str] = frozenset({
    "RightClick",
    "Attack",
    "Move",
    "Stop",
    "HoldPosition",
    "Patrol",
    "ScanMove",
})


@dataclass(frozen=True)
class CommandRecord:
    second: float
    ability: str
    kind: str  # "macro", "tactic", "micro", "other"
    x: Optional[float] = None
    y: Optional[float] = None


@dataclass(frozen=True)
class GameCommands:
    release: str
    enemy_race: str
    won: Optional[bool]
    duration: float
    commands: tuple[CommandRecord, ...]


def classify_ability(name: str) -> str:
    if name in ABILITY_TO_INTENT:
        return "macro"
    if name in TACTICAL_ABILITIES:
        return "tactic"
    if name in MICRO_ABILITIES:
        return "micro"
    return "other"


def extract_terran_commands(raw: bytes) -> list[GameCommands]:
    """Decode all Terran player command streams from a single ``.SC2Replay`` blob."""
    import sc2reader
    from sc2reader.events import CommandEvent

    replay = sc2reader.load_replay(io.BytesIO(raw), load_level=4)
    if len(replay.players) != 2:
        return []

    out: list[GameCommands] = []
    for idx, player in enumerate(replay.players):
        if player.play_race != "Terran":
            continue
        opponent = replay.players[1 - idx]
        won: Optional[bool] = None
        if replay.winner is not None:
            won = player in replay.winner.players
        records: list[CommandRecord] = []
        for ev in replay.game_events:
            if not isinstance(ev, CommandEvent) or ev.player != player or not ev.ability_name:
                continue
            loc = getattr(ev, "location", None)
            x = float(loc[0]) if loc is not None and len(loc) >= 2 else None
            y = float(loc[1]) if loc is not None and len(loc) >= 2 else None
            records.append(
                CommandRecord(
                    second=float(ev.second),
                    ability=ev.ability_name,
                    kind=classify_ability(ev.ability_name),
                    x=x,
                    y=y,
                )
            )
        out.append(
            GameCommands(
                release=replay.release_string or "",
                enemy_race=opponent.play_race or "Unknown",
                won=won,
                duration=float(replay.game_length.seconds) if replay.game_length else 0.0,
                commands=tuple(records),
            )
        )
    return out


def iter_replay_bytes(paths: list[str], *, limit: Optional[int] = None) -> Iterator[bytes]:
    """Yield raw ``.SC2Replay`` bytes from files, directories, or ``.zip`` archives."""
    seen = 0
    for raw_path in paths:
        p = Path(raw_path)
        if p.is_dir():
            files = sorted(list(p.rglob("*.SC2Replay")) + list(p.rglob("*.zip")))
        else:
            files = [p]
        for f in files:
            if f.suffix.lower() == ".zip":
                with zipfile.ZipFile(f) as zf:
                    for name in zf.namelist():
                        if not name.endswith(".SC2Replay"):
                            continue
                        yield zf.read(name)
                        seen += 1
                        if limit is not None and seen >= limit:
                            return
            elif f.suffix.lower() == ".sc2replay":
                yield f.read_bytes()
                seen += 1
                if limit is not None and seen >= limit:
                    return


def summarize(paths: list[str], *, limit: int = 50) -> dict:
    """Parse up to ``limit`` replays and summarize Terran tactical & macro commands."""
    games = 0
    errors = 0
    ability_counts: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    first_seen: dict[str, list[float]] = defaultdict(list)

    for raw in iter_replay_bytes(paths, limit=limit):
        try:
            terran_games = extract_terran_commands(raw)
        except Exception:
            errors += 1
            continue
        for g in terran_games:
            games += 1
            seen_in_game: set[str] = set()
            for c in g.commands:
                ability_counts[c.ability] += 1
                if c.ability in ABILITY_TO_INTENT:
                    intent_counts[ABILITY_TO_INTENT[c.ability].name] += 1
                if c.ability not in seen_in_game and (
                    c.ability in TACTICAL_ABILITIES or c.ability in ABILITY_TO_INTENT
                ):
                    seen_in_game.add(c.ability)
                    first_seen[c.ability].append(c.second)

    return {
        "games": games,
        "errors": errors,
        "tactical": {
            ab: {
                "per_game": round(ability_counts[ab] / max(games, 1), 2),
                "games_used": len(first_seen[ab]),
                "median_first_sec": round(statistics.median(first_seen[ab]), 1)
                if first_seen[ab]
                else None,
            }
            for ab in sorted(TACTICAL_ABILITIES, key=lambda a: -ability_counts[a])
            if ability_counts[ab] > 0
        },
        "macro_intents": dict(intent_counts.most_common(20)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Terran commands from SC2 replays")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="Summarize tactical and macro commands across replays")
    s.add_argument("paths", nargs="+", help=".SC2Replay files, directories, or .zip packs")
    s.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.cmd == "summary":
        report = summarize(args.paths, limit=args.limit)
        print(f"Terran games parsed: {report['games']} (errors: {report['errors']})")
        print("\nTactical / micro abilities (per game | games used | median first use):")
        for ab, info in list(report["tactical"].items())[:20]:
            print(
                f"  {ab:26s} {info['per_game']:6.2f}/g | "
                f"{info['games_used']:3d} games | first @{info['median_first_sec']}s"
            )
        print("\nTop mapped Macro Toolbox intents:")
        for name, cnt in list(report["macro_intents"].items())[:15]:
            print(f"  {name:26s} {cnt / max(report['games'], 1):6.2f}/g")


if __name__ == "__main__":
    main()
