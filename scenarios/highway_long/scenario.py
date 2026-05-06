"""
Highway 1500m — Rebalanced Local Blocker Traffic.

Modifications vs previous version:
- All 3 lanes now have roughly equal baseline speeds (~75% speed limit)
- Stochastic slow "blocker" vehicles injected into a random lane each episode
- Creates local congestion pockets instead of a global speed gradient
- Forces contextual overtaking reasoning rather than a fixed "always go left" policy
"""

import random
from pathlib import Path
from smarts.sstudio import gen_scenario
from smarts.sstudio.sstypes import (
    Distribution, Flow, Mission, Route, Scenario, Traffic, TrafficActor, TrapEntryTactic
)

# ── Vehicle Types ────────────────────────────────────────────────

# Baseline traffic — all lanes similar speed (~75% speed limit ≈ 10.4 m/s)
standard_car = TrafficActor(
    name="standard_car",
    max_speed=12.0,
    min_gap=Distribution(mean=4.0, sigma=1.5),
    speed=Distribution(mean=0.75, sigma=0.1),
)

# Slow blocker — creates local congestion pockets
blocker_car = TrafficActor(
    name="blocker_car",
    max_speed=7.0,
    min_gap=Distribution(mean=3.0, sigma=0.5),
    speed=Distribution(mean=0.45, sigma=0.08),  # ~6.2 m/s, well below limit
)

# ── Traffic Generation ───────────────────────────────────────────

traffic = {}
for variant in range(100):
    flows = []

    # All 3 lanes: balanced standard traffic
    for lane in range(3):
        rate = 60 * random.uniform(7, 13)  # similar density across lanes
        flows.append(
            Flow(
                route=Route(begin=("gneE3", lane, 0), end=("gneE3", lane, "max")),
                rate=rate,
                begin=random.uniform(0, 3),
                end=60 * 60,
                actors={standard_car: 1},
                randomly_spaced=True,
            )
        )

    # Inject slow blocker into a random lane (with ~70% probability per episode)
    # This creates the LOCAL congestion pockets that require contextual overtaking
    if random.random() < 0.50:
        blocker_lane = random.randint(0, 2)
        flows.append(
            Flow(
                route=Route(begin=("gneE3", blocker_lane, 50), end=("gneE3", blocker_lane, "max")),
                rate=60 * random.uniform(3, 6),  # sparse — not wall-to-wall blockers
                begin=random.uniform(5, 15),      # enters after standard traffic is present
                end=60 * 60,
                actors={blocker_car: 1},
                randomly_spaced=True,
            )
        )

    traffic[str(variant)] = Traffic(flows=flows)

# ── Ego Mission: center lane (Lane 1) ───────────────────────────

ego_missions = [
    Mission(
        route=Route(begin=("gneE3", 1, 10), end=("gneE3", 1, "max")),
        entry_tactic=TrapEntryTactic(start_time=15),
    )
]

gen_scenario(
    scenario=Scenario(traffic=traffic, ego_missions=ego_missions),
    output_dir=Path(__file__).parent,
)
