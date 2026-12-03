"""Army-level movement and rule-based control of units the RL policy does not
drive. Pure decision code, like ``bot.macro.build_order``: no ``sc2`` imports,
so everything here is unit-tested offline. ``bot/hybrid_bot.py`` issues the
orders."""
