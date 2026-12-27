"""fort_exam.py <rounds> [seed]: throw fixed armies at fixed positions and count what each side loses."""
import collections, sys, random; sys.path.insert(0, ".")
from sc2.bot_ai import BotAI
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.main import run_game
from sc2.player import Bot
from sc2.position import Point2
import run as entry
from bot.hybrid_bot import TerranHybridBot, ARMY_UNITS
from bot.macro.build_order import Intent, MacroPlanner
S = {U.MARINE: 1, U.MARAUDER: 2, U.SIEGETANK: 3, U.SIEGETANKSIEGED: 3, U.MEDIVAC: 2, U.PHOTONCANNON: 3, U.THOR: 6, U.HELLIONTANK: 2}
ARMY = {"bio": [(U.MARINE, 30), (U.MARAUDER, 8), (U.MEDIVAC, 4)], "bio+tank": [(U.MARINE, 26), (U.MARAUDER, 4), (U.MEDIVAC, 2), (U.SIEGETANK, 4)]}
FORT = {"tanks": [(U.SIEGETANKSIEGED, 4), (U.MARINE, 14)], "cannons": [(U.PYLON, 2), (U.PHOTONCANNON, 7)]}
CASES = [(a, f) for f in (sys.argv[3].split(",") if len(sys.argv) > 3 else FORT) for a in ARMY]
MacroPlanner.stance = lambda self, s: Intent.ATTACK
rounds = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
class Idle(BotAI):
    async def on_step(self, i): pass
idle = Idle()
def foe_units(): return [u for u in idle.all_own_units if u.type_id != U.SCV]
class T(TerranHybridBot):
    case = -1; phase = 0; until = 0.0; res = collections.defaultdict(list); rng = random.Random(seed)
    def _attack_target(self, centre): return self.fort
    async def _run_macro(self):
        state = self.executor.snapshot(); self._state = state; self._stance = Intent.ATTACK
        self.executor.threat_position = None
    async def on_step(self, i):
        if i == 0:
            await self.client.debug_upgrade()
        c = self.client
        if self.phase == 0 and self.time > self.until:
            self.case += 1
            if self.case >= rounds * len(CASES):
                await c.leave(); return
            dead = [u.tag for u in self.units if u.type_id != U.SCV] + [e.tag for e in foe_units() if e.type_id != U.COMMANDCENTER]
            if dead: await c.debug_kill_unit(dead)
            a, f = CASES[self.case % len(CASES)]
            r = self.rng
            spots = [p for p in self.expansion_locations_list if 30 < p.distance_to(self.start_location) and 25 < p.distance_to(self.enemy_start_locations[0])]
            r.seed(seed * 1000 + self.case // len(CASES)); self.fort = r.choice(sorted(spots, key=lambda p: (p.x, p.y)))
            start = min((p for p in self.expansion_locations_list if 38 < p.distance_to(self.fort) < 75), key=lambda p: (p.distance_to(self.game_info.map_center), p.x))
            self.start = start
            await c.debug_create_unit([[u, n, self.fort.towards(start, 5 if u != U.PYLON else 3), 2] for u, n in FORT[f]] + [[U.SUPPLYDEPOT, 1, self.fort.towards(start, -4), 2]])
            await c.debug_create_unit([[u, n, start, 1] for u, n in ARMY[a]])
            self.phase, self.until = 1, self.time + 3; return
        if self.phase == 1:
            if self.time < self.until: return
            self.phase, self.until = 2, self.time + 110
            self.hunt.__init__(); self.squads.reset(); self.regroup.reset(); self.siege.reset(); self._marching.clear()
            self.own0 = sum(S.get(u.type_id, 0) for u in self.units); self.foe0 = sum(S.get(e.type_id, 0) for e in foe_units()); self.t0 = self.time
        if self.phase != 2: return
        own = sum(S.get(u.type_id, 0) for u in self.units); foe = sum(S.get(e.type_id, 0) for e in foe_units())
        if foe == 0 or own <= 8 or self.time > self.until:
            self.res[CASES[self.case % len(CASES)]].append((self.own0 - own, self.own0, self.foe0 - foe, self.foe0, round(self.time - self.t0)))
            print("R", *CASES[self.case % len(CASES)], self.res[CASES[self.case % len(CASES)]][-1], flush=True)
            self.phase, self.until = 0, self.time + 1; return
        await super().on_step(i)
b = T(micro_mode="rl")
run_game(entry._resolve_map("AutomatonLE"), [Bot(Race.Terran, b), Bot(Race.Terran, idle)], realtime=False, random_seed=seed, game_time_limit=6000)
for k, v in b.res.items():
    n = len(v); print(f"SUM {k[0]:9s} vs {k[1]:8s} n={n} cleared={sum(x[2]==x[3] for x in v)}/{n} own_lost={sum(x[0] for x in v)/n:.1f}/{v[0][1]} foe_lost={sum(x[2] for x in v)/n:.1f}/{v[0][3]} sec={sum(x[4] for x in v)/n:.0f}")
