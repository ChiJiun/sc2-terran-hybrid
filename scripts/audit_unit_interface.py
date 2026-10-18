#!/usr/bin/env python3
"""Compare the UnitView protocol against the real ``sc2.unit.Unit``.

The offline suite tests the encoder against ``FakeUnit``, which I wrote from the
python-sc2 docs. Nothing checked that the fake matches reality, so the first real
game died on ``Unit.type_name``, which does not exist. This finds every such
mismatch at once instead of one per game launch.

Run inside the WSL venv:
    ~/sc2/venv/bin/python scripts/audit_unit_interface.py
"""

from __future__ import annotations

import sys

REQUIRED = [
    "tag",
    "position",
    "health",
    "health_max",
    "shield",
    "shield_max",
    "weapon_cooldown",
    "is_flying",
    "type_name",   # the one that broke
    "buffs",
    "is_structure",
    "is_snapshot",
    "can_attack",
    "type_id",
]

CANDIDATE_NAME_ATTRS = ["type_name", "name", "type_id"]


def main() -> int:
    try:
        from sc2.unit import Unit
    except ImportError as exc:
        print(f"cannot import sc2: {exc}")
        return 1

    members = set(dir(Unit))

    print("=== attributes the encoder and dispatcher assume ===")
    missing = []
    for attr in REQUIRED:
        ok = attr in members
        print(f"  {'OK     ' if ok else 'MISSING'}  {attr}")
        if not ok:
            missing.append(attr)

    print("\n=== how to get a unit's type name ===")
    for attr in CANDIDATE_NAME_ATTRS:
        print(f"  {'present' if attr in members else 'absent ':<8}  Unit.{attr}")

    print("\n=== anything name-ish on Unit ===")
    print(
        "  "
        + " ".join(
            sorted(m for m in members if "name" in m.lower() or "type" in m.lower())
        )
    )

    print("\n=== health / shield family ===")
    print(
        "  "
        + " ".join(sorted(m for m in members if "health" in m or "shield" in m))
    )

    print("\n=== cooldown / buff family ===")
    print(
        "  "
        + " ".join(sorted(m for m in members if "cooldown" in m or "buff" in m))
    )

    if missing:
        print(f"\nRESULT: {len(missing)} missing attribute(s): {missing}")
        return 1
    print("\nRESULT: the protocol matches Unit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
