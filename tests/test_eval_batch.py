"""Tests for the batch evaluation runner (no StarCraft II needed).

Games are played by an injected fake runner, so these tests cover everything
around the engine: argument parsing, the game plan, resume, retries, how
errored games are counted, provenance checks and the written reports.
"""

from __future__ import annotations

import json
import threading

import pytest

from evaluation import batch
from evaluation.batch import (
    Arm,
    ConfigError,
    MatchSpec,
    ResultStore,
    RunConfig,
    build_parser,
    build_report,
    config_from_args,
    effective_records,
    match_seed,
    pending_matches,
    plan_matches,
    render_summary,
    run_batch,
)


@pytest.fixture()
def code_dir(tmp_path):
    """A minimal stand-in for the bot checkout, so the code hash is stable."""
    d = tmp_path / "code"
    (d / "bot").mkdir(parents=True)
    (d / "bot" / "__init__.py").write_text("")
    (d / "run.py").write_text("print('bot')\n")
    return d


@pytest.fixture()
def model(tmp_path):
    p = tmp_path / "policy.onnx"
    p.write_bytes(b"fake onnx")
    return p


def make_config(model, games=2, **kw) -> RunConfig:
    base = dict(
        name="t",
        arms=[Arm("scripted", "scripted"), Arm("v8", "rl", str(model))],
        maps=["AutomatonLE", "KairosJunctionLE"],
        races=["Zerg"],
        difficulties=["Hard"],
        games_per_cell=games,
    )
    base.update(kw)
    return RunConfig(**base)


class FakeRunner:
    """Deterministic outcomes keyed by match id; records what it was asked."""

    def __init__(self, outcome=None):
        self.calls = []
        self.lock = threading.Lock()
        self.outcome = outcome or (lambda spec, n: {"won": spec.index % 2 == 0,
                                                     "result": "Victory" if spec.index % 2 == 0
                                                     else "Defeat",
                                                     "game_seconds": 600.0})

    def __call__(self, spec: MatchSpec, ctx: dict) -> dict:
        with self.lock:
            self.calls.append(spec.match_id)
            n = self.calls.count(spec.match_id)
        assert ctx["replay"].startswith("replays/") and ctx["log"].startswith("logs/")
        return self.outcome(spec, n)


def run(config, run_dir, code_dir, runner, **kw):
    return run_batch(config, run_dir, code_dir=code_dir, runner=runner, log=lambda s: None, **kw)


# --------------------------------------------------------------------------
# arms and arguments
# --------------------------------------------------------------------------


def test_arm_parse_forms(tmp_path):
    assert Arm.parse("scripted") == Arm("scripted", "scripted", None)
    a = Arm.parse("v8=rl:/m/v8.onnx")
    assert (a.label, a.micro_mode, a.model_path) == ("v8", "rl", "/m/v8.onnx")
    assert Arm.parse("rl:/m/ckpt_1.onnx").label == "rl-ckpt_1"


@pytest.mark.parametrize("bad", ["rl", "x=rl", "warp", "scripted:/m.onnx", "a b=scripted"])
def test_arm_parse_rejects_ambiguous_or_invalid(bad):
    with pytest.raises(ConfigError):
        Arm.parse(bad)


def test_rl_arm_expands_the_home_directory():
    assert "~" not in Arm.parse("rl:~/m.onnx").model_path


def parse(*argv):
    return build_parser().parse_args(["run", "--name", "t", *argv])


def test_cli_builds_a_multi_arm_config(model):
    args = parse("--arm", "scripted", "--arm", f"v8=rl:{model}",
                 "--maps", "AutomatonLE,KairosJunctionLE", "--maps", "YearZeroLE",
                 "--race", "Zerg,Protoss", "--difficulty", "Hard", "--games", "5")
    cfg = config_from_args(args, None)
    assert [a.label for a in cfg.arms] == ["scripted", "v8"]
    assert cfg.maps == ["AutomatonLE", "KairosJunctionLE", "YearZeroLE"]
    assert cfg.races == ["Zerg", "Protoss"]
    assert cfg.games_per_cell == 5 and cfg.game_time_limit == 1800


def test_cli_micro_shorthand(model):
    cfg = config_from_args(parse("--micro", "rl", "--model", str(model),
                                 "--maps", "AutomatonLE", "--games", "1"), None)
    assert cfg.arms == [Arm(f"rl-{model.stem}", "rl", str(model))]


@pytest.mark.parametrize("argv", [
    ["--maps", "AutomatonLE", "--games", "1"],  # no arm
    ["--micro", "scripted", "--games", "1"],  # no map
    ["--micro", "scripted", "--maps", "A", "--games", "0"],
    ["--micro", "scripted", "--maps", "A", "--games", "1", "--difficulty", "Impossible"],
    ["--micro", "scripted", "--maps", "A", "--games", "1", "--race", "Human"],
    ["--micro", "scripted", "--arm", "scripted", "--maps", "A", "--games", "1"],
    ["--model", "/m.onnx", "--maps", "A", "--games", "1"],
    ["--arm", "scripted", "--arm", "scripted", "--maps", "A", "--games", "1"],
])
def test_cli_rejects_bad_runs(argv):
    with pytest.raises(ConfigError):
        config_from_args(parse(*argv), None)


def test_resume_needs_only_the_name_and_can_add_games(model):
    saved = make_config(model, games=2)
    cfg = config_from_args(parse(), saved)
    assert cfg.fingerprint() == saved.fingerprint() and cfg.games_per_cell == 2
    assert config_from_args(parse("--games", "6"), saved).games_per_cell == 6


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------


def test_plan_interleaves_arms_and_pairs_seeds(model):
    specs = plan_matches(make_config(model, games=3))
    assert len(specs) == 2 * 2 * 3
    # Arms alternate, so a half-finished batch is balanced.
    assert [s.arm.label for s in specs[:4]] == ["scripted", "v8", "scripted", "v8"]
    # Same game index on the same map: same engine seed in every arm.
    by_key = {}
    for s in specs:
        by_key.setdefault((s.map_name, s.index), set()).add(s.seed)
    assert all(len(seeds) == 1 for seeds in by_key.values())
    assert len({s.seed for s in specs}) == 2 * 3
    assert len({s.match_id for s in specs}) == len(specs)


def test_seeds_are_stable_across_processes():
    assert match_seed("AutomatonLE", "Zerg", "Hard", 0) == match_seed("AutomatonLE", "Zerg", "Hard", 0)
    assert 0 <= match_seed("AutomatonLE", "Zerg", "Hard", 7) < 2**31


# --------------------------------------------------------------------------
# resume bookkeeping
# --------------------------------------------------------------------------


def rec(match_id, error=None, won=False):
    return {"match_id": match_id, "error": error, "won": won}


def test_effective_record_prefers_any_success_over_errors():
    recs = [rec("m", error="crash"), rec("m", won=True), rec("m", error="crash again")]
    assert effective_records(recs)["m"]["won"] is True
    assert effective_records([rec("x", error="a"), rec("x", error="b")])["x"]["error"] == "b"


def test_pending_skips_settled_games_and_caps_retries(model):
    specs = plan_matches(make_config(model, games=1))
    a, b, c, d = (s.match_id for s in specs)
    recs = [rec(a, won=True), rec(b, error="crash"), rec(c, error="x"), rec(c, error="y")]
    todo = {s.match_id for s in pending_matches(specs, recs, max_attempts=2)}
    assert todo == {b, d}


def test_store_ignores_a_truncated_last_line(tmp_path):
    store = ResultStore(tmp_path / "r.jsonl")
    store.append(rec("a", won=True))
    with store.path.open("a", encoding="utf-8") as f:
        f.write('{"match_id": "b", "err')
    assert [r["match_id"] for r in store.load()] == ["a"]


# --------------------------------------------------------------------------
# running a batch end to end with a fake engine
# --------------------------------------------------------------------------


def test_batch_plays_everything_and_writes_reports(tmp_path, model, code_dir):
    run_dir = tmp_path / "runs" / "t"
    runner = FakeRunner()
    report = run(make_config(model, games=2), run_dir, code_dir, runner, jobs=2)
    assert len(runner.calls) == 8
    assert report["finished_games"] == 8 and report["errored_games"] == 0
    for name in ("config.json", "results.jsonl", "report.json", "summary.md"):
        assert (run_dir / name).exists()
    arms = {a["label"]: a for a in report["arms"]}
    assert arms["scripted"]["wins"] == 2 and arms["scripted"]["played"] == 4
    assert len(report["comparisons"]) == 1
    assert report["comparisons"][0]["a"] == "v8" and report["comparisons"][0]["b"] == "scripted"
    lines = (run_dir / "results.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    for key in ("seed", "model_sha256", "bot_hash", "attempt", "wall_seconds", "log"):
        assert key in first
    assert not (run_dir / ".lock").exists()


def test_rerun_resumes_without_replaying_finished_games(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    cfg = make_config(model, games=1)

    def interrupt_after_two(spec, n, seen=[]):
        seen.append(spec.match_id)
        if len(seen) > 2:
            raise KeyboardInterrupt
        return {"won": True, "result": "Victory", "game_seconds": 1.0}

    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_dir, code_dir, FakeRunner(interrupt_after_two), jobs=1)
    assert len(ResultStore(run_dir / "results.jsonl").load()) == 2

    second = FakeRunner()
    report = run(cfg, run_dir, code_dir, second, jobs=1)
    assert len(second.calls) == 2  # only the two that never finished
    assert report["finished_games"] == 4


def test_raising_games_on_resume_adds_only_the_new_ones(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    more = FakeRunner()
    report = run(make_config(model, games=3), run_dir, code_dir, more)
    assert len(more.calls) == 8
    assert all(not mid.endswith("|000") for mid in more.calls)
    assert report["planned_games"] == 12 and report["finished_games"] == 12


def test_errored_games_are_retried_then_reported_not_lost(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"

    def flaky(spec, n):
        if spec.arm.label == "v8" and spec.map_name == "AutomatonLE":
            if spec.index == 0:
                return {"error": "engine crashed"}  # fails every attempt
            if n == 1:
                return {"error": "transient"}  # succeeds on retry
        return {"won": False, "result": "Defeat", "game_seconds": 300.0}

    runner = FakeRunner(flaky)
    report = run(make_config(model, games=2), run_dir, code_dir, runner, max_attempts=2)
    v8 = next(a for a in report["arms"] if a["label"] == "v8")
    assert v8["errors"] == 1  # the permanent one
    assert v8["played"] == 3 and v8["wins"] == 0  # not 4 losses
    assert report["errored_games"] == 1
    assert report["errors"][0]["attempts"] == 2
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Errored games" in summary and "engine crashed" in summary
    assert "not losses" in summary

    # A third run does not retry a game that has used up its attempts.
    again = FakeRunner(flaky)
    run(make_config(model, games=2), run_dir, code_dir, again, max_attempts=2)
    assert again.calls == []


def test_a_runner_exception_is_recorded_as_an_error(tmp_path, model, code_dir):
    def boom(spec, n):
        raise RuntimeError("worker launch failed")

    report = run(make_config(model, games=1), tmp_path / "t", code_dir, FakeRunner(boom),
                 max_attempts=1)
    assert report["errored_games"] == 4
    assert "worker launch failed" in report["errors"][0]["error"]


def test_resume_refuses_a_different_setup(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    with pytest.raises(ConfigError, match="different setup"):
        run(make_config(model, games=1, difficulties=["Harder"]), run_dir, code_dir, FakeRunner())


def test_resume_refuses_changed_bot_code_unless_allowed(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    (code_dir / "bot" / "macro.py").write_text("ATTACK_SUPPLY = 999\n")
    with pytest.raises(ConfigError, match="bot code changed"):
        run(make_config(model, games=2), run_dir, code_dir, FakeRunner())
    report = run(make_config(model, games=2), run_dir, code_dir, FakeRunner(),
                 allow_code_change=True)
    assert "code_changed_to" in report["meta"]


def test_resume_refuses_a_changed_model(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    model.write_bytes(b"retrained")
    with pytest.raises(ConfigError, match="model file changed"):
        run(make_config(model, games=1), run_dir, code_dir, FakeRunner())


def test_missing_model_is_refused_before_any_game(tmp_path, code_dir):
    cfg = make_config(tmp_path / "nope.onnx", games=1)
    runner = FakeRunner()
    with pytest.raises(ConfigError, match="not readable"):
        run(cfg, tmp_path / "t", code_dir, runner)
    assert runner.calls == []


def test_a_live_lock_blocks_a_second_batch(tmp_path, model, code_dir):
    import os

    run_dir = tmp_path / "t"
    run_dir.mkdir()
    (run_dir / ".lock").write_text(str(os.getppid()))  # a process that is alive
    with pytest.raises(ConfigError, match="in use"):
        run(make_config(model, games=1), run_dir, code_dir, FakeRunner())


def test_a_stale_lock_is_taken_over(tmp_path, model, code_dir):
    run_dir = tmp_path / "t"
    run_dir.mkdir()
    (run_dir / ".lock").write_text("999999999")
    report = run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    assert report["finished_games"] == 4


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------


def test_report_ignores_records_outside_the_plan(model):
    cfg = make_config(model, games=1)
    recs = [{"match_id": "ghost|X|Zerg|Hard|000", "error": None, "won": True}]
    assert build_report(cfg, recs)["finished_games"] == 0


def test_summary_renders_intervals_ties_and_verdicts(tmp_path, model, code_dir):
    def tie_some(spec, n):
        if spec.index == 0 and spec.arm.label == "v8":
            return {"won": False, "result": "Tie", "game_seconds": 1800.0}
        return {"won": True, "result": "Victory", "game_seconds": 600.0}

    report = run(make_config(model, games=2), tmp_path / "t", code_dir, FakeRunner(tie_some))
    text = render_summary(report, report["meta"])
    assert "95% Wilson CI" in text
    assert "| `v8` | 2/4 | 50.0% |" in text
    assert "inconclusive" in text
    assert "Per cell" in text and "AutomatonLE vs Zerg/Hard" in text
    assert "sha256" in text


def test_report_subcommand_rebuilds_outputs(tmp_path, model, code_dir, capsys):
    run_dir = tmp_path / "t"
    run(make_config(model, games=1), run_dir, code_dir, FakeRunner())
    (run_dir / "summary.md").unlink()
    assert batch.main(["report", str(run_dir)]) == 0
    assert (run_dir / "summary.md").exists()
    assert "Win rates" in capsys.readouterr().out


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, model, capsys):
    rc = batch.main(["run", "--name", "d", "--out-root", str(tmp_path), "--arm", "scripted",
                     "--arm", f"v8=rl:{model}", "--maps", "AutomatonLE", "--games", "2",
                     "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "4 games planned" in out and "seed=" in out
    assert not (tmp_path / "d").exists()


def test_cli_reports_config_errors_with_exit_code_2(tmp_path, capsys):
    rc = batch.main(["run", "--name", "d", "--out-root", str(tmp_path), "--arm", "rl",
                     "--maps", "A", "--games", "1"])
    assert rc == 2
    assert "explicit model path" in capsys.readouterr().err


def test_arena_module_exposes_the_cli():
    from evaluation import arena

    assert arena.main is not None
    with pytest.raises(SystemExit):
        arena.main(["--help"])


@pytest.mark.skipif(not hasattr(__import__("os"), "killpg"), reason="process groups are POSIX-only")
def test_a_game_spawned_after_an_interrupt_is_killed_at_once(tmp_path):
    """Race seen in a real run: the batch was interrupted while a thread was
    between its interrupted check and the spawn. The cleanup had already
    run, so the new game would have played to the end unattended."""
    import os
    import time

    fake_python = tmp_path / "fake_python"
    fake_python.write_text("#!/bin/sh\nsleep 60\n")
    os.chmod(fake_python, 0o755)
    interrupted = threading.Event()
    interrupted.set()
    registered, unregistered = [], []
    spec = MatchSpec(Arm("scripted", "scripted"), "AutomatonLE", "Zerg", "Hard", 0, 1)
    ctx = {
        "run_dir": tmp_path / "run", "timeout": 120, "python": str(fake_python),
        "code_dir": tmp_path, "game_time_limit": 1800, "ai_build": "Macro",
        "register": registered.append, "unregister": unregistered.append,
        "interrupted": interrupted,
        "replay": "replays/g.SC2Replay", "log": "logs/g.log",
    }
    started = time.monotonic()
    out = batch.subprocess_runner(spec, ctx)
    assert out == {"interrupted": True}
    assert time.monotonic() - started < 30
    assert len(registered) == 1 and unregistered == registered
    assert registered[0].poll() is not None  # the worker is gone
