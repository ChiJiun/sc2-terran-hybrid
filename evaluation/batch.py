"""Batch evaluation runner: many games, in parallel, resumable.

Design points, each one there because the naive version gets it wrong:

* **One process per game.** StarCraft II and burnysc2 keep global state and a
  crashed engine can wedge the Python process that drove it. A worker
  subprocess per game isolates that, and lets a hung game be killed on a
  wall-clock timeout without losing the batch.
* **Append-only results log** (``results.jsonl``). A finished game is
  written the moment it ends, so an interrupted batch resumes by re-running
  the same command: completed games are skipped, in-flight ones are replayed.
* **Arms are interleaved** (game 0 of every arm, then game 1, ...), so a batch
  stopped half way is still balanced, and anything that drifts over time
  (machine load, a co-tenant's training run) hits every arm alike.
* **Paired seeds.** Game *i* on a map uses the same engine seed in every arm.
  Outcomes still diverge as soon as the bots act differently, but the opening
  conditions are shared, which removes one source of variance for free.
* **The code under test is pinned.** The run records a hash of ``bot/`` and
  ``run.py`` (and each model file) and refuses to resume against different
  code unless told to, because other people edit ``bot/`` while a long batch
  runs. ``--code-dir`` points the workers at a frozen snapshot instead of the
  live checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from evaluation.arena import EvalReport, MatchResult, compare

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_ROOT = PROJECT_ROOT / "evaluation" / "reports"

MICRO_MODES = ("rl", "scripted")
RACES = ("Terran", "Zerg", "Protoss", "Random")
DIFFICULTIES = (
    "VeryEasy", "Easy", "Medium", "MediumHard", "Hard", "Harder",
    "VeryHard", "CheatVision", "CheatMoney", "CheatInsane",
)
AI_BUILDS = ("RandomBuild", "Rush", "Timing", "Power", "Macro", "Air")

CONFIG_FILE = "config.json"
RESULTS_FILE = "results.jsonl"
REPORT_FILE = "report.json"
SUMMARY_FILE = "summary.md"
LOCK_FILE = ".lock"


class ConfigError(ValueError):
    """Bad arguments, or a resume that would mix incompatible games."""


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    label: str
    micro_mode: str
    model_path: Optional[str] = None

    @classmethod
    def parse(cls, text: str) -> "Arm":
        """``LABEL=MODE[:MODEL]`` or ``MODE[:MODEL]``.

        ``scripted`` · ``v8=rl:~/sc2/eval_models/v8.onnx`` ·
        ``rl:/abs/path/model.onnx`` (label defaults to ``rl-<model stem>``).
        """
        label, sep, rest = text.partition("=")
        if not sep:
            label, rest = "", text
        mode, _, model = rest.partition(":")
        mode = mode.strip().lower()
        if mode not in MICRO_MODES:
            raise ConfigError(f"arm {text!r}: micro mode must be one of {MICRO_MODES}")
        model = os.path.expanduser(model.strip()) if model.strip() else None
        if mode == "rl" and not model:
            raise ConfigError(
                f"arm {text!r}: an rl arm needs an explicit model path "
                "(e.g. rl:~/sc2/eval_models/x.onnx) so the result says which policy played"
            )
        if mode == "scripted" and model:
            raise ConfigError(f"arm {text!r}: scripted micro takes no model")
        if not label:
            label = mode if mode == "scripted" else f"rl-{Path(model).stem}"
        if any(c in label for c in "|/\\ "):
            raise ConfigError(f"arm label {label!r} may not contain '|', '/', '\\' or spaces")
        return cls(label=label, micro_mode=mode, model_path=model)


@dataclass
class RunConfig:
    name: str
    arms: list
    maps: list
    races: list
    difficulties: list
    games_per_cell: int
    game_time_limit: int = 1800
    ai_build: str = "Macro"

    def validate(self) -> None:
        if not self.arms:
            raise ConfigError("no arms: pass --arm (repeatable) or --micro")
        labels = [a.label for a in self.arms]
        if len(set(labels)) != len(labels):
            raise ConfigError(f"duplicate arm labels: {labels}")
        if not self.maps:
            raise ConfigError("no maps")
        for r in self.races:
            if r not in RACES:
                raise ConfigError(f"race {r!r} not in {RACES}")
        for d in self.difficulties:
            if d not in DIFFICULTIES:
                raise ConfigError(f"difficulty {d!r} not in {DIFFICULTIES}")
        if self.ai_build not in AI_BUILDS:
            raise ConfigError(f"ai build {self.ai_build!r} not in {AI_BUILDS}")
        if self.games_per_cell < 1:
            raise ConfigError("--games must be at least 1")
        if self.game_time_limit < 60:
            raise ConfigError("--game-time-limit is in game seconds and must be >= 60")

    def fingerprint(self) -> dict:
        """Everything that must match for old and new games to be pooled.

        ``games_per_cell`` is deliberately absent: raising it on a resume is how
        more games are added to a run whose intervals still overlap.
        """
        d = self.to_dict()
        d.pop("games_per_cell")
        d.pop("name")
        return d

    def to_dict(self) -> dict:
        d = asdict(self)
        d["arms"] = [asdict(a) for a in self.arms]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = dict(d)
        d["arms"] = [Arm(**a) for a in d["arms"]]
        return cls(**d)


@dataclass(frozen=True)
class MatchSpec:
    arm: Arm
    map_name: str
    race: str
    difficulty: str
    index: int
    seed: int

    @property
    def match_id(self) -> str:
        return f"{self.arm.label}|{self.map_name}|{self.race}|{self.difficulty}|{self.index:03d}"

    @property
    def cell(self) -> str:
        return f"{self.map_name} vs {self.race}/{self.difficulty}"

    @property
    def file_stem(self) -> str:
        return self.match_id.replace("|", "__")


def match_seed(map_name: str, race: str, difficulty: str, index: int) -> int:
    """Deterministic engine seed shared by every arm for game ``index``."""
    return zlib.crc32(f"{map_name}|{race}|{difficulty}|{index}".encode()) & 0x7FFFFFFF


def plan_matches(config: RunConfig) -> list:
    """All games of the run, interleaved so that arms alternate."""
    specs = []
    for index in range(config.games_per_cell):
        for map_name in config.maps:
            for race in config.races:
                for difficulty in config.difficulties:
                    seed = match_seed(map_name, race, difficulty, index)
                    for arm in config.arms:
                        specs.append(MatchSpec(arm, map_name, race, difficulty, index, seed))
    return specs


# ----------------------------------------------------------------------
# provenance
# ----------------------------------------------------------------------


def file_sha256(path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def bot_code_hash(code_dir: Path) -> str:
    """Hash of everything that decides how the bot plays."""
    h = hashlib.sha256()
    files = sorted(code_dir.glob("bot/**/*.py")) + [code_dir / "run.py"]
    for p in files:
        if p.is_file():
            h.update(p.relative_to(code_dir).as_posix().encode())
            h.update(b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()


def code_identity(code_dir: Path) -> dict:
    ident = {"code_dir": str(code_dir), "bot_hash": bot_code_hash(code_dir)}
    marker = code_dir / ".eval_snapshot.json"
    if marker.exists():
        try:
            ident.update(json.loads(marker.read_text(encoding="utf-8")))
            return ident
        except ValueError:
            pass
    try:
        ident["commit"] = subprocess.run(
            ["git", "-C", str(code_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(code_dir), "status", "--porcelain", "--", "bot", "run.py"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        ident["bot_dirty"] = bool(dirty)
    except (OSError, subprocess.SubprocessError):
        ident["commit"] = None
    return ident


# ----------------------------------------------------------------------
# results store
# ----------------------------------------------------------------------


class ResultStore:
    """Append-only JSONL. One line per finished attempt, never rewritten."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def load(self) -> list:
        if not self.path.exists():
            return []
        records = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                # A half-written last line from a hard kill. Drop it; that game
                # will simply be replayed.
                print(f"warning: ignoring unreadable line {n} of {self.path}", file=sys.stderr)
        return records

    def append(self, record: dict) -> None:
        line = json.dumps(record, sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


def effective_records(records: list) -> dict:
    """``match_id -> record`` used for statistics.

    The latest successful attempt wins. A match with only errored attempts
    keeps its latest error, so it shows up as errored, never as a loss.
    """
    out: dict = {}
    for r in records:
        mid = r["match_id"]
        prev = out.get(mid)
        if prev is None or r.get("error") is None or prev.get("error") is not None:
            out[mid] = r
    return out


def attempts_by_match(records: list) -> dict:
    counts: dict = {}
    for r in records:
        counts[r["match_id"]] = counts.get(r["match_id"], 0) + 1
    return counts


def pending_matches(specs: list, records: list, max_attempts: int) -> list:
    """Games still to play: never succeeded and attempts remain."""
    eff = effective_records(records)
    attempts = attempts_by_match(records)
    todo = []
    for s in specs:
        rec = eff.get(s.match_id)
        if rec is not None and rec.get("error") is None:
            continue
        if attempts.get(s.match_id, 0) >= max_attempts:
            continue
        todo.append(s)
    return todo


# ----------------------------------------------------------------------
# aggregation and rendering
# ----------------------------------------------------------------------


def _to_result(rec: dict) -> MatchResult:
    return MatchResult(
        opponent=f"{rec['race']}/{rec['difficulty']}",
        micro_mode=rec["micro_mode"],
        won=bool(rec.get("won")),
        game_seconds=float(rec.get("game_seconds") or 0.0),
        error=rec.get("error"),
        result=rec.get("result") or "",
        map_name=rec.get("map_name", ""),
        replay=rec.get("replay"),
        details={"match_id": rec["match_id"]},
    )


def build_report(config: RunConfig, records: list) -> dict:
    """Aggregate the effective records of the planned games into a report."""
    planned = {s.match_id: s for s in plan_matches(config)}
    eff = {k: v for k, v in effective_records(records).items() if k in planned}
    attempts = attempts_by_match(records)

    per_arm = {a.label: EvalReport(label=a.label) for a in config.arms}
    per_cell: dict = {}
    for mid, rec in sorted(eff.items()):
        spec = planned[mid]
        res = _to_result(rec)
        per_arm[spec.arm.label].results.append(res)
        key = (spec.cell, spec.arm.label)
        per_cell.setdefault(key, EvalReport(label=spec.arm.label)).results.append(res)

    arms = [per_arm[a.label] for a in config.arms]
    comparisons = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            # Later arms are compared against earlier ones; list the baseline
            # (conventionally scripted) first on the command line.
            comparisons.append(compare(arms[j], arms[i]))

    cells = []
    for (cell, label), rep in sorted(per_cell.items()):
        d = rep.to_dict()
        d.pop("results")
        cells.append({"cell": cell, **d})

    errors = [
        {"match_id": mid, "error": rec["error"], "attempts": attempts.get(mid, 1),
         "log": rec.get("log")}
        for mid, rec in sorted(eff.items()) if rec.get("error") is not None
    ]
    return {
        "name": config.name,
        "generated_at": _now(),
        "config": config.to_dict(),
        "planned_games": len(planned),
        "finished_games": sum(1 for r in eff.values() if r.get("error") is None),
        "errored_games": len(errors),
        "arms": [r.to_dict() for r in arms],
        "cells": cells,
        "comparisons": comparisons,
        "errors": errors,
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_summary(report: dict, meta: Optional[dict] = None) -> str:
    """Human-readable Markdown summary of a ``build_report`` payload."""
    cfg = report["config"]
    meta = meta or {}
    lines = [
        f"# Evaluation: {report['name']}",
        "",
        f"Generated {report['generated_at']}. "
        f"{report['finished_games']}/{report['planned_games']} planned games finished, "
        f"{report['errored_games']} errored.",
        "",
        "## Setup",
        "",
        f"- Opponents: built-in AI, races {', '.join(cfg['races'])}, "
        f"difficulty {', '.join(cfg['difficulties'])}, build {cfg['ai_build']}",
        f"- Maps: {', '.join(cfg['maps'])}",
        f"- Games per (arm, map, race, difficulty) cell: {cfg['games_per_cell']}",
        f"- Game time limit: {cfg['game_time_limit']} game seconds (reaching it is a Tie, "
        "which counts as a non-win)",
    ]
    code = meta.get("code") or {}
    if code:
        lines.append(
            f"- Bot code: commit `{code.get('commit')}`"
            + (" (bot/ had uncommitted changes)" if code.get("bot_dirty") else "")
            + f", bot hash `{str(code.get('bot_hash'))[:12]}`, from `{code.get('code_dir')}`"
        )
    lines += ["- Arms:"]
    models = meta.get("models") or {}
    for a in cfg["arms"]:
        model = a.get("model_path")
        sha = models.get(a["label"])
        lines.append(
            f"  - `{a['label']}`: micro={a['micro_mode']}"
            + (f", model `{model}` (sha256 `{str(sha)[:12]}`)" if model else "")
        )

    lines += [
        "",
        "## Win rates",
        "",
        "Errored games are excluded from the win rate and the interval; they are not losses.",
        "",
        "| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in report["arms"]:
        lines.append(
            f"| `{a['label']}` | {a['wins']}/{a['played']} | {_pct(a['win_rate'])} | "
            f"[{_pct(a['ci_low'])}, {_pct(a['ci_high'])}] | {a['ties']} | {a['errors']} | "
            f"{a['median_game_seconds'] / 60:.1f} min |"
        )

    if report["comparisons"]:
        lines += [
            "",
            "## Comparisons",
            "",
            "Verdict rule: an arm is called better only when the two 95% Wilson intervals "
            "do not overlap (conservative). The difference interval (Newcombe) is "
            "supplementary.",
            "",
            "| A | B | A − B | 95% CI of difference | Verdict |",
            "|---|---|---|---|---|",
        ]
        for c in report["comparisons"]:
            lines.append(
                f"| `{c['a']}` | `{c['b']}` | {c['delta'] * 100:+.1f} pts | "
                f"[{c['delta_ci_low'] * 100:+.1f}, {c['delta_ci_high'] * 100:+.1f}] | "
                f"{c['verdict']} |"
            )
        warns = [w for c in report["comparisons"] for w in c["warnings"]]
        for w in dict.fromkeys(warns):
            lines.append(f"\n> warning: {w}")

    if report["cells"]:
        lines += [
            "",
            "## Per cell",
            "",
            "| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in report["cells"]:
            lines.append(
                f"| {c['cell']} | `{c['label']}` | {c['wins']}/{c['played']} | "
                f"{_pct(c['win_rate'])} | [{_pct(c['ci_low'])}, {_pct(c['ci_high'])}] | "
                f"{c['ties']} | {c['errors']} |"
            )

    if report["errors"]:
        lines += ["", "## Errored games", ""]
        for e in report["errors"]:
            lines.append(
                f"- `{e['match_id']}` ({e['attempts']} attempt(s)): {e['error']}"
                + (f" — log `{e['log']}`" if e.get("log") else "")
            )
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: Path, config: RunConfig, records: list, meta: dict) -> dict:
    report = build_report(config, records)
    report["meta"] = meta
    (run_dir / REPORT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / SUMMARY_FILE).write_text(render_summary(report, meta), encoding="utf-8")
    return report


# ----------------------------------------------------------------------
# running
# ----------------------------------------------------------------------

Runner = Callable[[MatchSpec, dict], dict]
"""``runner(spec, ctx) -> record fields``. ``ctx`` has run_dir, replay, log,
timeout, python, code_dir, game_time_limit, ai_build. Injectable for tests."""


def subprocess_runner(spec: MatchSpec, ctx: dict) -> dict:
    """Play one game in a fresh worker process with a wall-clock timeout."""
    run_dir = Path(ctx["run_dir"])
    result_path = run_dir / "tmp" / f"{spec.file_stem}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)
    log_path = run_dir / ctx["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path = run_dir / ctx["replay"]
    replay_path.parent.mkdir(parents=True, exist_ok=True)

    worker_spec = {
        "map_name": spec.map_name,
        "difficulty": spec.difficulty,
        "micro_mode": spec.arm.micro_mode,
        "opponent_race": spec.race,
        "model_path": spec.arm.model_path,
        "save_replay_as": str(replay_path),
        "random_seed": spec.seed,
        "game_time_limit": ctx["game_time_limit"],
        "ai_build": ctx["ai_build"],
    }
    cmd = [ctx["python"], "-m", "evaluation.arena", "worker",
           "--spec", json.dumps(worker_spec), "--result", str(result_path)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ctx["code_dir"]) + os.pathsep + env.get("PYTHONPATH", "")
    env["MICRO_MODE"] = spec.arm.micro_mode
    if spec.arm.model_path:
        env["MICRO_MODEL_PATH"] = spec.arm.model_path
    env.setdefault("PYTHONUNBUFFERED", "1")

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# {spec.match_id} seed={spec.seed}\n# {' '.join(cmd[:4])}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(ctx["code_dir"]), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        ctx["register"](proc)
        interrupted = ctx.get("interrupted")
        if interrupted is not None and interrupted.is_set():
            # The batch was interrupted between the check in play_once and the
            # spawn; its cleanup may already have run, so nobody else will
            # kill this game.
            _kill_tree(proc)
            ctx["unregister"](proc)
            return {"interrupted": True}
        try:
            code = proc.wait(timeout=ctx["timeout"])
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            return {"error": f"timeout: no result after {ctx['timeout']} s wall clock"}
        finally:
            ctx["unregister"](proc)

    if result_path.exists():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError:
            payload = None
        result_path.unlink(missing_ok=True)
        if payload is not None:
            return payload
    if ctx.get("interrupted") and ctx["interrupted"].is_set():
        return {"interrupted": True}
    return {"error": f"worker exited with code {code} and wrote no result; see log"}


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the worker and the SC2 process it spawned (same process group)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover
        pass


class RunLock:
    """Stops two batches from writing the same run directory at once."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / LOCK_FILE

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                if not self._stale():
                    raise ConfigError(
                        f"{self.path.parent} is in use by another evaluation (pid "
                        f"{self.path.read_text().strip()}); delete {self.path} if that is wrong"
                    )
                self.path.unlink(missing_ok=True)
        raise ConfigError(f"could not lock {self.path}")

    def _stale(self) -> bool:
        try:
            pid = int(self.path.read_text().strip())
        except (OSError, ValueError):
            return True
        if pid == os.getpid():
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except (PermissionError, OSError):
            return False
        return False

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def prepare_run(run_dir: Path, config: RunConfig, code: dict, *, allow_code_change: bool) -> dict:
    """Write or check ``config.json``. Returns the provenance metadata."""
    models = {a.label: file_sha256(a.model_path) for a in config.arms if a.model_path}
    for a in config.arms:
        if a.model_path and models[a.label] is None:
            raise ConfigError(f"arm {a.label}: model {a.model_path} is not readable")
    cfg_path = run_dir / CONFIG_FILE
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        old = RunConfig.from_dict(saved["config"])
        if old.fingerprint() != config.fingerprint():
            raise ConfigError(
                f"{run_dir} was started with a different setup; use a new --name.\n"
                f"  saved: {json.dumps(old.fingerprint(), sort_keys=True)}\n"
                f"  now:   {json.dumps(config.fingerprint(), sort_keys=True)}"
            )
        if saved.get("models") != models:
            raise ConfigError(f"{run_dir}: a model file changed since the run started")
        if saved["code"].get("bot_hash") != code["bot_hash"] and not allow_code_change:
            raise ConfigError(
                f"{run_dir}: bot code changed since the run started "
                f"({saved['code'].get('bot_hash', '')[:12]} -> {code['bot_hash'][:12]}). "
                "Pooling games played by different code would not be a fair comparison. "
                "Point --code-dir at the original snapshot, or pass --allow-code-change."
            )
        meta = {"code": saved["code"], "models": models, "started_at": saved.get("started_at")}
        if saved["code"].get("bot_hash") != code["bot_hash"]:
            meta["code_changed_to"] = code
    else:
        meta = {"code": code, "models": models, "started_at": _now()}
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps({"config": config.to_dict(), **meta}, indent=2), encoding="utf-8"
    )
    return meta


def run_batch(
    config: RunConfig,
    run_dir: Path,
    *,
    jobs: int = 1,
    code_dir: Path = PROJECT_ROOT,
    python: str = sys.executable,
    timeout: float = 3600.0,
    max_attempts: int = 2,
    allow_code_change: bool = False,
    runner: Runner = subprocess_runner,
    log: Callable[[str], None] = print,
) -> dict:
    config.validate()
    run_dir = Path(run_dir)
    code_dir = Path(code_dir).resolve()
    code = code_identity(code_dir)

    with RunLock(run_dir):
        meta = prepare_run(run_dir, config, code, allow_code_change=allow_code_change)
        store = ResultStore(run_dir / RESULTS_FILE)
        records = store.load()
        specs = plan_matches(config)
        todo = pending_matches(specs, records, max_attempts)
        done = len(specs) - len(todo)
        log(f"{config.name}: {len(specs)} planned, {done} already settled, "
            f"{len(todo)} to play with {jobs} job(s)")

        active: set = set()
        active_lock = threading.Lock()
        interrupted = threading.Event()

        def register(p):
            with active_lock:
                active.add(p)

        def unregister(p):
            with active_lock:
                active.discard(p)

        def play(spec: MatchSpec) -> list:
            """Play one game, retrying an errored attempt up to ``max_attempts``."""
            records = []
            while not interrupted.is_set():
                rec = play_once(spec)
                if rec is None:
                    break
                records.append(rec)
                if rec["error"] is None or rec["attempt"] >= max_attempts:
                    break
            return records

        def play_once(spec: MatchSpec) -> Optional[dict]:
            if interrupted.is_set():
                return None
            attempt = attempts_by_match(store.load()).get(spec.match_id, 0) + 1
            suffix = "" if attempt == 1 else f"__try{attempt}"
            ctx = {
                "run_dir": run_dir, "timeout": timeout, "python": python,
                "code_dir": code_dir, "game_time_limit": config.game_time_limit,
                "ai_build": config.ai_build, "register": register,
                "unregister": unregister, "interrupted": interrupted,
                "replay": f"replays/{spec.file_stem}{suffix}.SC2Replay",
                "log": f"logs/{spec.file_stem}{suffix}.log",
            }
            started = time.monotonic()
            try:
                fields = runner(spec, ctx)
            except Exception as exc:  # a bug in the runner must not kill the batch
                fields = {"error": f"runner failed: {type(exc).__name__}: {exc}"}
            if fields.get("interrupted") or interrupted.is_set():
                return None
            replay = fields.get("replay")
            replay_rel = ctx["replay"] if replay and (run_dir / ctx["replay"]).exists() else None
            record = {
                "match_id": spec.match_id,
                "arm": spec.arm.label,
                "micro_mode": spec.arm.micro_mode,
                "model_path": spec.arm.model_path,
                "model_sha256": meta["models"].get(spec.arm.label),
                "map_name": spec.map_name,
                "race": spec.race,
                "difficulty": spec.difficulty,
                "index": spec.index,
                "seed": spec.seed,
                "attempt": attempt,
                "won": bool(fields.get("won")) and fields.get("error") is None,
                "result": fields.get("result") or "",
                "error": fields.get("error"),
                "game_seconds": float(fields.get("game_seconds") or 0.0),
                "wall_seconds": round(time.monotonic() - started, 1),
                "replay": replay_rel,
                "log": ctx["log"],
                "details": fields.get("details") or {},
                "bot_hash": code["bot_hash"],
                "commit": code.get("commit"),
                "finished_at": _now(),
            }
            store.append(record)
            return record

        finished = 0
        pool = ThreadPoolExecutor(max_workers=max(1, jobs))
        try:
            futures = {pool.submit(play, s): s for s in todo}
            for fut in as_completed(futures):
                recs = fut.result()
                if not recs:
                    continue
                finished += 1
                for rec in recs:
                    mark = ("E" if rec["error"]
                            else {"Victory": "W", "Tie": "T"}.get(rec["result"], "L"))
                    log(f"[{done + finished}/{len(specs)}] {mark} {rec['match_id']} "
                        f"try {rec['attempt']}, {rec['game_seconds'] / 60:.1f} min game, "
                        f"{rec['wall_seconds']:.0f} s wall"
                        + (f"  -- {rec['error']}" if rec["error"] else ""))
                write_outputs(run_dir, config, store.load(), meta)
        except KeyboardInterrupt:
            interrupted.set()
            log("interrupted: stopping running games; re-run the same command to resume")
            with active_lock:
                procs = list(active)
            for p in procs:
                _kill_tree(p)
            pool.shutdown(wait=True, cancel_futures=True)
            write_outputs(run_dir, config, store.load(), meta)
            raise
        pool.shutdown(wait=True)
        report = write_outputs(run_dir, config, store.load(), meta)
    log(f"report: {run_dir / SUMMARY_FILE}")
    return report


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------


def _split(values) -> list:
    out = []
    for v in values or []:
        out += [x.strip() for x in v.split(",") if x.strip()]
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m evaluation.arena",
        description="Batch evaluation against the built-in AI (parallel, resumable).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="play (or resume) a batch of games")
    r.add_argument("--name", required=True,
                   help="run name; results go to <out-root>/<name>/ and re-running resumes")
    r.add_argument("--arm", action="append", default=None, metavar="[LABEL=]MODE[:MODEL]",
                   help="an arm to evaluate, repeatable: scripted, or v8=rl:~/sc2/eval_models/v8.onnx")
    r.add_argument("--micro", choices=MICRO_MODES, default=None,
                   help="shorthand for a single arm (use --arm for several)")
    r.add_argument("--model", default=None, help="model for --micro rl")
    r.add_argument("--maps", action="append", default=None, metavar="MAP[,MAP...]")
    r.add_argument("--race", action="append", default=None, metavar="RACE[,RACE...]",
                   help=f"opponent race(s): {', '.join(RACES)}")
    r.add_argument("--difficulty", action="append", default=None, metavar="LEVEL[,LEVEL...]")
    r.add_argument("--ai-build", default=None, choices=AI_BUILDS)
    r.add_argument("--games", type=int, default=None,
                   help="games per (arm, map, race, difficulty) cell; raise it to add games")
    r.add_argument("--game-time-limit", type=int, default=None,
                   help="game seconds before the engine declares a Tie (default 1800)")
    r.add_argument("--jobs", type=int, default=1, help="games in parallel (default 1)")
    r.add_argument("--timeout", type=float, default=3600.0,
                   help="wall-clock seconds before a game is killed and recorded as errored")
    r.add_argument("--max-attempts", type=int, default=2,
                   help="attempts per game before an error is final (default 2)")
    r.add_argument("--out-root", default=str(DEFAULT_REPORTS_ROOT))
    r.add_argument("--code-dir", default=str(PROJECT_ROOT),
                   help="checkout or snapshot whose bot/ the workers import")
    r.add_argument("--python", default=sys.executable, help="interpreter for the workers")
    r.add_argument("--allow-code-change", action="store_true",
                   help="resume even though bot/ changed since the run started")
    r.add_argument("--dry-run", action="store_true", help="print the plan and exit")

    rep = sub.add_parser("report", help="rebuild report.json and summary.md from results")
    rep.add_argument("run_dir")

    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--spec", required=True)
    w.add_argument("--result", required=True)
    return p


def config_from_args(args, saved: Optional[RunConfig]) -> RunConfig:
    """Build the run config, falling back to a saved one for anything omitted.

    So resuming is just ``run --name X`` (optionally with a larger ``--games``).
    """
    arms = [Arm.parse(a) for a in (args.arm or [])]
    if args.micro:
        if args.arm:
            raise ConfigError("use either --micro/--model or --arm, not both")
        arms = [Arm.parse(args.micro + (f":{args.model}" if args.model else ""))]
    elif args.model:
        raise ConfigError("--model needs --micro rl")

    def pick(new, old, default):
        if new:
            return new
        return old if old is not None else default

    cfg = RunConfig(
        name=args.name,
        arms=pick(arms, saved.arms if saved else None, []),
        maps=pick(_split(args.maps), saved.maps if saved else None, []),
        races=pick(_split(args.race), saved.races if saved else None, ["Zerg"]),
        difficulties=pick(_split(args.difficulty), saved.difficulties if saved else None, ["Hard"]),
        games_per_cell=args.games or (saved.games_per_cell if saved else 0),
        game_time_limit=args.game_time_limit or (saved.game_time_limit if saved else 1800),
        ai_build=args.ai_build or (saved.ai_build if saved else "Macro"),
    )
    cfg.validate()
    return cfg


def _load_saved(run_dir: Path) -> Optional[RunConfig]:
    path = run_dir / CONFIG_FILE
    if not path.exists():
        return None
    return RunConfig.from_dict(json.loads(path.read_text(encoding="utf-8"))["config"])


def _worker(args) -> int:
    """Child process: play one game and write its result as JSON."""
    from evaluation.arena import play_match

    spec = json.loads(args.spec)
    result = play_match(
        spec["map_name"], spec["difficulty"], spec["micro_mode"],
        opponent_race=spec["opponent_race"], model_path=spec.get("model_path"),
        save_replay_as=spec.get("save_replay_as"), random_seed=spec.get("random_seed"),
        game_time_limit=spec.get("game_time_limit"), ai_build=spec.get("ai_build", "Macro"),
    )
    payload = asdict(result)
    tmp = Path(args.result + ".part")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, args.result)
    print(f"EVAL RESULT {json.dumps(payload)}", flush=True)
    return 0


def _raise_interrupt(signum, frame):  # pragma: no cover - signal path
    raise KeyboardInterrupt


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run" and threading.current_thread() is threading.main_thread():
        # A plain kill of the batch must still take its SC2 processes down;
        # they live in their own process groups and would otherwise orphan.
        signal.signal(signal.SIGTERM, _raise_interrupt)
    if args.command == "worker":
        return _worker(args)
    if args.command == "report":
        run_dir = Path(args.run_dir)
        saved = json.loads((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        config = RunConfig.from_dict(saved["config"])
        meta = {k: v for k, v in saved.items() if k != "config"}
        write_outputs(run_dir, config, ResultStore(run_dir / RESULTS_FILE).load(), meta)
        print((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
        return 0

    run_dir = Path(args.out_root) / args.name
    try:
        config = config_from_args(args, _load_saved(run_dir))
        if args.dry_run:
            specs = plan_matches(config)
            print(f"{len(specs)} games planned for {run_dir}:")
            for s in specs:
                print(f"  {s.match_id}  seed={s.seed}")
            return 0
        if args.jobs > 2:
            print(f"note: --jobs {args.jobs}; each game is a full SC2 process (~1-2 GB RAM)",
                  file=sys.stderr)
        run_batch(
            config, run_dir, jobs=args.jobs, code_dir=Path(args.code_dir),
            python=args.python, timeout=args.timeout, max_attempts=args.max_attempts,
            allow_code_change=args.allow_code_change,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
