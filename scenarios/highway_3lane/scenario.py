"""
Highway 3-Lane Scenario for Hierarchical RL Training.

- 3-lane straight road (edge: gneE3, 200m, speed limit 13.89 m/s ≈ 50 km/h)
- Mixed-speed traffic across all lanes:
  - Lane 0 (right): slow traffic (max_speed=8 m/s)
  - Lane 1 (center): medium traffic (max_speed=11 m/s)
  - Lane 2 (left): fast traffic (max_speed=13 m/s)
- Ego starts in lane 0 with delayed entry to ensure traffic is present
"""

import random
from itertools import combinations
from pathlib import Path

from smarts.sstudio import gen_scenario
from smarts.sstudio.sstypes import (
    Distribution,
    Flow,
    Mission,
    Route,
    Scenario,
    Traffic,
    TrafficActor,
    TrapEntryTactic,
)

# NOTE: speed.mean is SUMO "speedFactor" — a MULTIPLIER of the road's speed limit
# (13.89 m/s = 50 km/h). So 0.55 means 55% of speed limit ≈ 7.6 m/s.
# max_speed caps absolute speed. sigma is deviation of the speedFactor.

slow_car = TrafficActor(
    name="slow_car",
    max_speed=8,
    min_gap=Distribution(mean=5, sigma=1.5),
    speed=Distribution(mean=0.55, sigma=0.05),  # ~7.6 m/s
)

medium_car = TrafficActor(
    name="medium_car",
    max_speed=11,
    min_gap=Distribution(mean=4, sigma=1.0),
    speed=Distribution(mean=0.75, sigma=0.05),  # ~10.4 m/s
)

fast_car = TrafficActor(
    name="fast_car",
    max_speed=13.5,
    min_gap=Distribution(mean=3.5, sigma=0.8),
    speed=Distribution(mean=0.9, sigma=0.05),  # ~12.5 m/s
)


# ── Traffic Flows ───────────────────────────────────────────────
# Generate multiple traffic configurations for training diversity

traffic = {}
for variant in range(100):
    flows = []

    # Lane 0 (right) — slow traffic
    flows.append(
        Flow(
            route=Route(
                begin=("gneE3", 0, 0),
                end=("gneE3", 0, "max"),
            ),
            rate=60 * random.uniform(8, 15),
            begin=random.uniform(0, 3),
            end=60 * 15,
            actors={slow_car: 1},
            randomly_spaced=True,
        )
    )

    # Lane 1 (center) — medium traffic
    flows.append(
        Flow(
            route=Route(
                begin=("gneE3", 1, 0),
                end=("gneE3", 1, "max"),
            ),
            rate=60 * random.uniform(6, 12),
            begin=random.uniform(0, 3),
            end=60 * 15,
            actors={medium_car: 1},
            randomly_spaced=True,
        )
    )

    # Lane 2 (left) — fast traffic (sparser)
    flows.append(
        Flow(
            route=Route(
                begin=("gneE3", 2, 0),
                end=("gneE3", 2, "max"),
            ),
            rate=60 * random.uniform(4, 8),
            begin=random.uniform(0, 3),
            end=60 * 15,
            actors={fast_car: 1},
            randomly_spaced=True,
        )
    )

    traffic[str(variant)] = Traffic(flows=flows)

# ── Ego Mission ─────────────────────────────────────────────────
# Start in lane 0, offset 10m, delayed start so traffic is present

ego_missions = [
    Mission(
        route=Route(
            begin=("gneE3", 0, 10),
            end=("gneE3", 0, "max"),
        ),
        entry_tactic=TrapEntryTactic(start_time=15),
    )
]

# ── Generate Scenario ──────────────────────────────────────────

gen_scenario(
    scenario=Scenario(
        traffic=traffic,
        ego_missions=ego_missions,
    ),
    output_dir=Path(__file__).parent,
)
