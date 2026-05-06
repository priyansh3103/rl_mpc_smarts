# SMARTS Usage Guide & API Reference

## Quick Start

```bash
# Activate environment
cd ~/Desktop/Priyansh_smarts
source smarts_env/bin/activate

# Run simulation
python run_smarts.py
```

---

## Observations (Agent State)

The environment returns observations as a dictionary for each agent:

```python
obs = {
    "agent-007": {
        "active": 1,  # Agent is active
        "steps_completed": 1,
        "distance_travelled": 0.0,
        
        # *** Most Important ***
        "ego_vehicle_state": {
            "position": array([x, y]),          # World position (meters)
            "heading": 1.10,                    # Yaw angle (radians)
            "speed": 0.15,                      # Velocity (m/s)
            "angular_velocity": [0, 0, 0],      # 3D rotation rate
            "box": [3.68, 1.47, 1.4],          # Length, width, height (meters)
            "linear_velocity": [...],           # 3D velocity vector
            "lane_id": "...",                   # Current lane ID
            "lane_index": 0,                    # Lane index in road segment
            "road_id": "...",                   # Current road ID
        },
        
        # Nearby vehicles
        "neighborhood_vehicle_states": [
            {
                "id": "vehicle_id",
                "position": [x, y],
                "heading": angle,
                "speed": velocity,
                ...
            },
            ...  # More vehicles
        ],
        
        # Planned route info (if enabled)
        "waypoint_paths": None or Waypoints,
        
        # Events during step
        "events": {
            "collisions": 0,              # Number of collisions
            "off_road": 0,               # Off-road event
            "off_route": 0,              # Deviated from route
            "on_shoulder": 0,            # On road shoulder
            "wrong_way": 0,              # Wrong way driving
            "not_moving": 0,             # Agent stuck
            ...
        }
    }
}
```

---

## Actions (Agent Control)

The TargetPose action expects a 4-element tuple:

```python
action = (target_x, target_y, target_heading, duration)
```

**Parameters:**
- `target_x`, `target_y` (float): Target position in world frame (meters)
- `target_heading` (float): Target heading/yaw angle (radians, range: [-π, π])
- `duration` (float): Time to reach target (seconds, valid range ~0.001 - 60)

**Example:**
```python
ego_pos = obs["ego_vehicle_state"]["position"]
ego_heading = obs["ego_vehicle_state"]["heading"]

# Move forward 5m, keep heading, 2 second duration
action = (ego_pos[0] + 5 * np.cos(ego_heading),
          ego_pos[1] + 5 * np.sin(ego_heading),
          ego_heading,
          2.0)
```

---

## Step Return Values

```python
obs, reward, terminated, truncated, info = env.step({"agent-007": action})
```

- **obs** (dict): Observations (same format as above)
- **reward** (dict): `{"agent-007": float}` - reward for this step
- **terminated** (dict): `{"agent-007": bool}` - episode ended (goal/failure)
- **truncated** (dict): `{"agent-007": bool}` - max steps reached
- **info** (dict): Diagnostic info

---

## Environment Configuration

### AgentInterface Options

```python
from smarts.core.agent_interface import AgentInterface, DoneCriteria
from smarts.core.controllers import ActionSpaceType

agent_interface = AgentInterface(
    # Observation options
    waypoint_paths=False,                  # Include route waypoints
    neighborhood_vehicle_states=True,      # Include nearby vehicles
    road_waypoints=False,                  # Road center waypoints
    drivable_area_grid_map=False,         # Drivable area grid
    occupancy_grid_map=False,             # Occupancy grid
    top_down_rgb=False,                   # RGB camera image
    lidar_point_cloud=False,              # LiDAR point cloud
    
    # Vehicle state options
    accelerometer=True,                    # Accelerometer readings
    lane_positions=True,                   # Lane position info
    signals=False,                         # Traffic signals
    occlusion_map=False,                   # Occlusion mask
    
    # Action/control
    action=ActionSpaceType.TargetPose,    # How to control
    max_episode_steps=1000,                # Max steps per episode
    
    # When to end episode
    done_criteria=DoneCriteria(
        collision=False,                   # End on collision
        off_road=False,                    # End if off road
        off_route=False,                   # End if off route
        on_shoulder=False,
        wrong_way=False,
        not_moving=False,
        agents_alive=None,                 # All agents alive check
    ),
)
```

---

##Available Action Spaces

- **TargetPose**: Specify target (x, y, heading, duration)
- **TrajectoryAction**: Provide trajectory of poses
- **LaneFollowingAction**: Follow lane at target speed
- **DistanceAlongLaneAction**: Move specific distance along current lane

---

## Environment Creation

```python
from smarts.env.gymnasium.hiway_env_v1 import HiWayEnvV1
from pathlib import Path

scenario_dir = Path("path/to/scenario")

env = HiWayEnvV1(
    scenarios=[str(scenario_dir)],           # List of scenario paths
    agent_interfaces={
        "agent-007": agent_interface,        # Agent -> interface mapping
    },
    headless=True,                           # No visualization
    fixed_timestep_sec=0.1,                  # Timestep size
    seed=42,                                 # Random seed
)

# Reset and run
obs, info = env.reset()
for step in range(max_steps):
    actions = {"agent-007": agent_action(obs["agent-007"])}
    obs, reward, terminated, truncated, info = env.step(actions)
    if terminated["agent-007"] or truncated["agent-007"]:
        break
env.close()
```

---

## Coordinate Systems

- **World Frame**: X-Y plane, angle measured counter-clockwise from East
- **Heading**: Angle in radians, typically [-π, π]
- **Position**: (x, y) meters from world origin

---

## Available Scenarios

Located in `smarts_repo/scenarios/sumo/`:

- `loop` - Simple circular track
- `straight` - Straight road with traffic
- `intersection` - Multi-way intersection
- `merge` - Highway merge
- `figure_eight` - Figure-8 track
- `minicity` - Small city environment
- `cloverleaf` - Cloverleaf highway interchange
- `roundabout` - Traffic circle
- `zoo_intersection` - Complex intersection

---

## Reward Function

Default reward is based on progress/efficiency. Customize by:

1. Subclassing the environment
2. Overriding `compute_reward()` method
3. Returning custom scalar reward

---

## Multi-Agent Simulation

```python
agent_interfaces = {
    "agent-001": AgentInterface(...),
    "agent-002": AgentInterface(...),
    "agent-003": AgentInterface(...),
}

env = HiWayEnvV1(
    scenarios=[str(scenarios_dir)],
    agent_interfaces=agent_interfaces,
    ...
)

# All agents step simultaneously
actions = {
    "agent-001": action_1,
    "agent-002": action_2,
    "agent-003": action_3,
}
obs, reward, terminated, truncated, info = env.step(actions)
```

---

## Common Issues & Solutions

### Issue: Episode ends immediately

**Solution:** Disable done criteria that might trigger:
```python
done_criteria=DoneCriteria(
    collision=False,
    off_road=False,
    off_route=False,
)
```

### Issue: Action out of bounds

**Solution:** Ensure action tuple has 4 elements and values are reasonable:
```python
# Correct format
action = (float_x, float_y, float_heading_rad, float_duration_sec)
```

### Issue: Slow simulation

**Solution:**
- Disable unused observations (waypoints, lidar, etc.)
- Reduce neighborhood vehicle tracking
- Increase timestep
- Reduce max_episode_steps

### Issue: Memory issues

**Solution:**
- Use `headless=True`
- Reduce number of background vehicles
- Disable camera/LiDAR rendering

---

## Performance Tips

1. **Batch observations**: Process multiple agents' observations together
2. **Cache scenarios**: Reuse loaded scenarios across episodes
3. **Use headless mode**: Faster than visualization
4. **Optimize actions**: Pre-compute action trajectories
5. **Profile**: Use `cProfile` to find bottlenecks

---

## Advanced: Custom Scenarios

1. Define road network (OpenDRIVE or SUMO XML)
2. Specify agent start positions
3. Define traffic patterns
4. Create `scenario.py` with SST configuration

See `smarts_repo/examples/` for templates.

---

## Resources

- [SMARTS GitHub](https://github.com/huawei-noah/SMARTS)
- [SMARTS Docs](https://smarts.readthedocs.io/en/latest/)
- [Gymnasium](https://gymnasium.farama.org/)
- [SUMO Documentation](https://sumo.dlr.de/docs/)

---

Generated: May 2026
