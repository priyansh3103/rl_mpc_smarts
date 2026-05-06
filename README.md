# SMARTS Simulator Setup Guide

## Overview

This directory contains a minimal SMARTS (Scalable Multi-Agent Reinforcement Learning Traffic Simulator) setup for autonomous driving research on Ubuntu Linux.

### What is SMARTS?

SMARTS is an open-source simulator designed for autonomous vehicle research, providing:
- Multi-agent traffic simulation
- Realistic SUMO-based traffic modeling
- Rich observation space (ego state, neighbors, waypoints, etc.)
- Continuous control action spaces
- Compatible with Gymnasium/OpenAI Gym interface

---

## Project Structure

```
Priyansh_smarts/
├── smarts_env/                 # Python virtual environment
├── run_smarts.py              # Minimal working example
├── scenarios/                 # (Optional) Custom scenarios
└── README.md                  # This file
```

---

## Installation

### Prerequisites

- Ubuntu 20.04 or later
- Python 3.9+
- Git

### Setup Steps (Already Completed)

1. **Create virtual environment**
   ```bash
   python3 -m venv smarts_env
   source smarts_env/bin/activate
   ```

2. **Upgrade pip and tools**
   ```bash
   pip install --upgrade pip setuptools wheel
   ```

3. **Install SMARTS from GitHub**
   ```bash
   pip install "smarts[camera-obs,gymnasium] @ git+https://github.com/huawei-noah/SMARTS.git"
   ```

4. **Verify installation**
   ```bash
   python -c "from smarts.env.gymnasium_compat_env import GymV26CompatEnv; print('SMARTS OK')"
   ```

---

## Quick Start

### Activate the Virtual Environment

```bash
cd ~/Desktop/Priyansh_smarts
source smarts_env/bin/activate
```

### Run the Minimal Example

```bash
python run_smarts.py
```

**Expected output:**
- Environment setup messages
- Simulation steps with ego vehicle position, speed, and heading
- Final episode statistics

---

## Understanding SMARTS Components

### 1. Observations

When stepping the environment, you receive observations with:

```python
obs.ego_vehicle_state          # Current vehicle state (position, heading, speed, etc.)
obs.neighborhood_vehicle_states # Nearby vehicles
obs.waypoint_paths             # Planned route waypoints
obs.events                     # Collision/off-road events
obs.distance_travelled         # Distance covered in episode
obs.time_left                  # Episode time remaining
```

**Key ego state attributes:**
- `position`: (x, y) coordinate in world frame
- `heading`: Yaw angle in radians
- `speed`: Velocity in m/s
- `length`, `width`: Vehicle dimensions

### 2. Action Space

SMARTS supports multiple action spaces:

**TargetPose Action** (Used in example):
- Input: `(target_x, target_y, target_heading)`
- The controller automatically tracks the target pose
- Output: low-level steering + acceleration

**Lane Following Action**:
- Input: `(target_speed, lane_offset, lane_id)`

**Direct Trajectory Action**:
- Input: A trajectory of (x, y, heading) points

### 3. Agent Interface

The `AgentInterface` defines what the agent can observe:

```python
from smarts.core.agent_interface import AgentInterface, AgentType
from smarts.core.controllers import ActionSpaceType

agent_interface = AgentInterface(
    max_episode_steps=500,              # Max steps per episode
    action=ActionSpaceType.TargetPose,  # Action type
    agenttype=AgentType.Full,           # Full vehicle control
    waypoint_paths=True,                # Get waypoint info
    neighborhood_vehicle_states=True,   # Get nearby vehicles
    drivable_area_grid_points=False,    # Spatial grid data
)
```

---

## Scenario Format

SMARTS scenarios consist of:

```
scenario_dir/
├── scenario.py               # Scenario definition
├── traffic/                  # SUMO traffic files
│   ├── *.net.xml            # Road network
│   ├── *.rou.xml            # Vehicle routes
│   ├── *.vtype.xml          # Vehicle types
│   └── ...
├── missions/                # (Optional) Agent mission definitions
└── bubbles/ or agents/      # (Optional) Social agent configs
```

Built-in scenarios are located in:
```
smarts/scenarios/sumo_scenarios/
```

Common built-in scenarios:
- `loop/` - Simple circular track
- `straight/` - Straight road with traffic
- `intersection/` - Multi-way intersection
- `merge/` - Highway merge scenario
- `roundabout/` - Traffic circle

---

## Running Different Scenarios

To use a different built-in scenario, modify `run_smarts.py`:

```python
from pathlib import Path
import smarts

# Change this line:
scenario_dir = Path(smarts.__file__).parent / "scenarios" / "sumo_scenarios" / "intersection"

scenario = Scenario(scenario_dir)
```

---

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'smarts'`

**Solution:** Ensure virtual environment is activated:
```bash
source smarts_env/bin/activate
which python  # Should show bin inside smarts_env
```

### Issue: `No scenario found`

**Solution:** Verify SMARTS scenario directory:
```bash
python -c "from pathlib import Path; import smarts; print(Path(smarts.__file__).parent / 'scenarios')"
```

### Issue: Simulation exits immediately

**Solution:** Check for exception messages in terminal. May need to allow SUMO to start. Install SUMO if missing:
```bash
sudo apt update
sudo apt install sumo sumo-doc sumo-tools
```

### Issue: Out of Memory or Very Slow

**Solution:** Reduce simulation parameters:
- Decrease `max_episode_steps`
- Reduce number of background vehicles
- Disable unnecessary observations

---

## Key SMARTS Concepts

### Action Execution

```python
action = (target_x, target_y, target_heading)  # TargetPose action

obs, reward, terminated, truncated, info = env.step({
    "agent-007": action
})
```

### Episode Flow

```python
# Start episode
obs, info = env.reset()

# Step loop
for t in range(max_steps):
    action = policy(obs)                        # Compute action
    obs, reward, terminated, truncated, info = env.step({"agent-007": action})
    
    if terminated or truncated:
        break

env.close()
```

### Multi-Agent Setup

```python
env = GymV26CompatEnv(
    scenario=scenario,
    agent_specs={
        "agent-1": AgentSpec(...),
        "agent-2": AgentSpec(...),
        # ... more agents
    },
)

# Step with actions for each agent
env.step({
    "agent-1": action_1,
    "agent-2": action_2,
})
```

---

## Advanced Usage

### Custom Observation and Reward

Subclass `Env` for custom logic:

```python
from smarts.env.gymnasium_compat_env import GymV26CompatEnv

class CustomSMARTSEnv(GymV26CompatEnv):
    def compute_reward(self, obs, info):
        # Custom reward function
        speed = obs.ego_vehicle_state.speed
        return speed * 0.1  # Reward for speed

    def observation(self, obs):
        # Custom observation processing
        return {
            "position": obs.ego_vehicle_state.position,
            "speed": obs.ego_vehicle_state.speed,
        }
```

### Recording Trajectories

```python
env = GymV26CompatEnv(
    scenario=scenario,
    agent_specs=agent_specs,
    visdom=False,          # Disable visualization
    headless=False,        # Show visualization
    record_dir="./videos", # Save video
)
```

---

## Next Steps

1. **Modify `run_smarts.py`** for your use case
2. **Create custom scenarios** or workflows
3. **Implement RL policies** for the agent
4. **Experiment with different action spaces**
5. **Add more agents** for multi-agent scenarios

---

## Resources

- **SMARTS GitHub:** https://github.com/huawei-noah/SMARTS
- **SMARTS Docs:** https://smarts.readthedocs.io/en/latest/
- **Gymnasium:** https://gymnasium.farama.org/
- **SUMO:** https://sumo.dlr.de/docs/

---

## Dependencies Installed

- `smarts` - Main simulator
- `gymnasium` - Environment interface
- `numpy` - Numerical computing
- `pybullet` - Physics simulation
- `panda3d` - 3D graphics
- `scipy`, `shapely` - Geometry and math
- `twisted` - Async networking
- `pyyaml` - Configuration files

---

## Tips for Efficient Development

1. **Cache scenarios** in memory to avoid reloading
2. **Use headless mode** for faster iteration
3. **Profile code** to find bottlenecks
4. **Start simple** with few agents and short episodes
5. **Monitor memory usage** with `psutil`

---

Generated: May 2025
