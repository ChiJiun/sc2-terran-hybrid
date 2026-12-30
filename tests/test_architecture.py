"""Architectural guards on the deployed package.

The submission zip ships ``bot/`` but not ``train/``, and depends on
``onnxruntime`` but not torch. Nothing in the type system enforces that, and the
failure mode is nasty: the bot imports fine on a dev machine that happens to have
torch installed, then dies on the ladder with an ImportError and forfeits every
match. So the boundary is asserted here by static inspection, which works without
StarCraft II and without uninstalling anything.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOT_ROOT = PROJECT_ROOT / "bot"

# Modules that legitimately need the sc2 API. Everything else under bot/ must be
# importable without a StarCraft II installation, which is what lets the encoder,
# the action space and the scripted micro be tested locally.
SC2_DEPENDENT = {
    "bot/micro/dispatcher.py", "bot/macro/executor.py", "bot/hybrid_bot.py", "bot/raider.py",
}

FORBIDDEN_IMPORTS = {"torch", "torchvision", "tensorboard", "gymnasium", "onnx"}
"""``onnx`` is the export-side library; the bot only needs ``onnxruntime``."""


def bot_modules() -> list[Path]:
    return sorted(BOT_ROOT.rglob("*.py"))


def imported_roots(path: Path) -> set[str]:
    """Top-level package names imported by a module, at any nesting depth.

    Walks the AST rather than importing, so a module that needs sc2 can still be
    inspected on a machine without it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
    return roots


def test_the_bot_package_is_not_empty():
    assert bot_modules(), "no modules found under bot/"


@pytest.mark.parametrize("module", bot_modules(), ids=lambda p: p.name)
def test_no_bot_module_imports_a_training_only_dependency(module: Path):
    """torch is ~200 MB; the whole submission zip is capped at 50 MB."""
    offenders = imported_roots(module) & FORBIDDEN_IMPORTS
    assert not offenders, (
        f"{module.relative_to(PROJECT_ROOT)} imports {sorted(offenders)}, "
        "which is not shipped in the ladder zip"
    )


@pytest.mark.parametrize("module", bot_modules(), ids=lambda p: p.name)
def test_no_bot_module_imports_the_train_package(module: Path):
    """``train/`` is excluded from the archive, so importing it would raise on
    the ladder even though it resolves fine during development."""
    assert "train" not in imported_roots(module), (
        f"{module.relative_to(PROJECT_ROOT)} imports train/, which is not packaged"
    )


def test_only_the_designated_modules_touch_the_sc2_api():
    """Keeps the offline-testable surface from silently shrinking.

    Every module that gains an ``sc2`` import loses its local test coverage, so
    that has to be a deliberate, visible decision.
    """
    for module in bot_modules():
        rel = module.relative_to(PROJECT_ROOT).as_posix()
        if "sc2" in imported_roots(module):
            assert rel in SC2_DEPENDENT, (
                f"{rel} newly imports sc2; either add it to SC2_DEPENDENT and accept "
                "that it can no longer be unit-tested locally, or keep it decoupled"
            )


def test_the_offline_modules_really_do_import_without_sc2():
    """Belt and braces: actually import them, in a process with no sc2 present."""
    assert "sc2" not in sys.modules, "test environment unexpectedly has sc2 loaded"
    import bot.common.unit_types  # noqa: F401
    import bot.macro.bases  # noqa: F401
    import bot.macro.build_order  # noqa: F401
    import bot.macro.placement  # noqa: F401
    import bot.macro.scouting  # noqa: F401
    import bot.macro.strategy  # noqa: F401
    import bot.micro.actions  # noqa: F401
    import bot.micro.encoder  # noqa: F401
    import bot.micro.rl_policy  # noqa: F401
    import bot.micro.scripted  # noqa: F401
    import bot.tactics.army  # noqa: F401
    import bot.tactics.dodge  # noqa: F401
    import bot.tactics.drop  # noqa: F401


def test_the_encoder_and_action_space_are_shared_not_duplicated():
    """Training and deployment must agree on the observation layout.

    A second copy of these constants in ``train/`` would let the two drift, and
    the resulting bot would quietly play a different policy than the one whose
    training curve was measured.
    """
    from bot.micro.actions import ACTION_DIM
    from bot.micro.encoder import OBS_DIM
    from train.networks import Actor

    actor = Actor()
    assert actor.obs_dim == OBS_DIM
    assert actor.action_dim == ACTION_DIM


def test_train_modules_are_free_to_import_torch():
    """The inverse guard: confirms the split is real, not that torch is banned."""
    train_root = PROJECT_ROOT / "train"
    roots: set[str] = set()
    for module in train_root.rglob("*.py"):
        roots |= imported_roots(module)
    assert "torch" in roots, "training code should be using torch"


# --------------------------------------------------------------------------
# train/deploy observation parity
# --------------------------------------------------------------------------

# Fields the executor is allowed to leave at their default (or populates via
# ``**self._enemy_intel_summary()`` / ``hybrid_bot`` after ``snapshot()``).
SNAPSHOT_OPTIONAL_FIELDS = {
    "prices",
    "enemy_armor_upgrade",
    "enemy_attack_upgrade",
    "enemy_prod_buildings",
    "enemy_refineries",
    "enemy_tech_buildings",
    "enemy_workers_seen",
    "winrate_ema",
    "winrate_delta_30s",
}


def _macro_state_kwargs_assigned_in_snapshot() -> set[str]:
    """Keyword names passed to ``MacroState(...)`` inside ``snapshot()``.

    Parsed statically so this works with no StarCraft II installed, which is the
    only way it can run alongside the rest of the offline suite.
    """
    source = (PROJECT_ROOT / "bot" / "macro" / "executor.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "snapshot":
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "MacroState"
                ):
                    return {kw.arg for kw in call.keywords if kw.arg}
    raise AssertionError("could not find the MacroState(...) call inside snapshot()")


def test_executor_populates_every_macro_state_field():
    """Guards a whole class of train/deploy mismatch.

    A field declared on ``MacroState`` but never assigned in ``snapshot()`` keeps
    its default forever on the ladder, while the training environment supplies a
    real value. The observation the policy sees then differs between training and
    deployment -- silently, with no error, and in a way no unit test of either
    half would notice.

    This is not hypothetical: ``enemy_army_supply_seen`` was exactly this bug. It
    is declared on ``MacroState``, read by ``hybrid_bot`` and fed into the
    encoder's relative-strength feature, but the executor never set it, so that
    feature was pinned at 1.0 in every real game.
    """
    from dataclasses import fields

    from bot.macro.build_order import MacroState

    declared = {f.name for f in fields(MacroState)} - SNAPSHOT_OPTIONAL_FIELDS
    assigned = _macro_state_kwargs_assigned_in_snapshot()
    missing = declared - assigned
    assert not missing, (
        f"MacroExecutor.snapshot() never populates {sorted(missing)}; "
        "these keep their defaults on the ladder while training supplies real "
        "values, which silently changes the observation the policy sees"
    )


def test_every_field_the_bot_feeds_the_encoder_is_populated():
    """Narrower, sharper version of the guard above.

    Whatever ``hybrid_bot`` reads off the macro state and passes into
    ``encode_group`` must be real, because those values land directly in the
    observation vector.
    """
    source = (PROJECT_ROOT / "bot" / "hybrid_bot.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    consumed: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "state"
        ):
            consumed.add(node.attr)

    assert consumed, "hybrid_bot reads nothing off the macro state -- test is stale"
    assigned = _macro_state_kwargs_assigned_in_snapshot()
    missing = consumed - assigned - SNAPSHOT_OPTIONAL_FIELDS
    assert not missing, (
        f"hybrid_bot reads {sorted(missing)} but the executor never populates them"
    )


def _bot_calls(name: str) -> list[ast.Call]:
    tree = ast.parse((PROJECT_ROOT / "bot" / "hybrid_bot.py").read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if called == name:
                found.append(node)
    return found


def test_the_bot_builds_its_action_mask_with_the_function_the_trainer_uses():
    """The deployed half of ``test_the_trainer_does_not_build_its_own_action_mask``.

    Two hand-written masks drifted once already (the trainer passed
    ``is_stimmed=False`` for every unit while the bot passed the real buff).
    """
    assert not _bot_calls("legal_mask")
    assert len(_bot_calls("group_masks")) == 1


def test_the_bot_reports_the_supply_of_the_fight_not_of_the_whole_army():
    """Training feeds ``army_supply`` of the two sides that are fighting. The bot
    used to pass its whole army against everything visible on the map, so the
    strength feature drifted from the training distribution in long games."""
    (call,) = _bot_calls("encode_group")
    kwargs = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert kwargs["own_supply"].startswith("army_supply(")
    assert kwargs["enemy_supply"].startswith("army_supply(")


def test_no_method_is_defined_twice():
    """The second definition silently replaces the first. That once switched
    the scouting worker off, and nothing but the game log showed it."""
    twice = []
    for package in ("bot", "evaluation", "train"):
        for path in sorted((PROJECT_ROOT / package).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for scope in ast.walk(tree):
                if not isinstance(scope, (ast.Module, ast.ClassDef)):
                    continue
                names = [
                    n.name for n in scope.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.decorator_list
                ]
                twice += [f"{path.name}: {n}" for n in set(names) if names.count(n) > 1]
    assert not twice, twice
