# SMARTS Simulation — Complete Reference Guide

> Master reference for building vehicle controllers in SMARTS.
> Covers coordinate systems, observation formats, action spaces, heading conventions,
> utility functions, and lessons learned from debugging.

---

## Table of Contents

1. [Coordinate System & Heading Convention](#1-coordinate-system--heading-convention)
2. [Observation Structure](#2-observation-structure)
3. [Waypoint Paths](#3-waypoint-paths)
4. [Action Spaces](#4-action-spaces)
5. [Key Utility Functions](#5-key-utility-functions)
6. [Vehicle Physics (Ackermann Chassis)](#6-vehicle-physics-ackermann-chassis)
7. [Environment Setup](#7-environment-setup)
8. [Bugs We Found & How We Fixed Them](#8-bugs-we-found--how-we-fixed-them)
9. [Rules & Gotchas for Future Work](#9-rules--gotchas-for-future-work)
10. [File Reference](#10-file-reference)

---

## 1. Coordinate System & Heading Convention

### World Coordinate System

SMARTS uses a standard **X-Y plane** with **Z up**:

```
        +Y (North)
         |
         |
-X ------+------ +X (East)
         |
         |
        -Y (South)
```

- Positions are `[x, y, z]` with `z` typically 0 for ground-level.
- The coordinate system comes from the underlying map (SUMO/OpenDRIVE).

### Heading Convention (⚠️ CRITICAL — read carefully)

**Source**: `smarts/core/coordinates.py` → `class Heading(float)`

```
"In this space we use radians, 0 is facing north, and turn counter-clockwise."
```

| SMARTS Heading | Direction | Math Angle (`atan2`) |
|----------------|-----------|---------------------|
| `0`            | North (+Y) | `π/2`              |
| `π/2`          | West  (-X) | `π`                |
| `π` or `-π`    | South (-Y) | `-π/2` or `3π/2`   |
| `-π/2`         | East  (+X) | `0`                |

**Conversion formulas:**

```
math_angle    = smarts_heading + π/2
smarts_heading = math_angle - π/2
```

**Heading range**: `[-π, π]` (enforced by the `Heading.__new__()` constructor).

### Why This Matters

`np.arctan2(dy, dx)` returns a **standard math angle** (0 = East, CCW positive).
SMARTS heading has **0 = North, CCW positive**. They are offset by π/2.

**NEVER directly subtract a SMARTS heading from an `arctan2` result.** You must
convert to the same convention first. See [Section 8](#8-bugs-we-found--how-we-fixed-them) for the exact bugs this caused.

---

## 2. Observation Structure

When using the `hiway-v1` gym environment with dict observations, the observation
for each agent is a nested dictionary.

### Ego Vehicle State

**Access**: `obs["agent-id"]["ego_vehicle_state"]`

| Key                | Type         | Description                                      |
|--------------------|--------------|--------------------------------------------------|
| `position`         | `float64[3]` | World position `[x, y, z]`                       |
| `heading`          | `float32`    | SMARTS heading in radians `[-π, π]`, 0 = North   |
| `speed`            | `float32`    | Scalar speed in m/s                               |
| `steering`         | `float32`    | Current steering angle in radians                 |
| `yaw_rate`         | `float32`    | Rotational speed in rad/s                         |
| `lane_index`       | `int8`       | Current lane index (0 = rightmost)                |
| `lane_id`          | `string`     | Unique lane identifier string                     |
| `linear_velocity`  | `float32[3]` | Velocity vector `[vx, vy, vz]` in m/s            |
| `angular_velocity` | `float32[3]` | Angular velocity vector in rad/s                  |
| `box`              | `float32[3]` | Bounding box `[length, width, height]` in meters  |
| `mission`          | `dict`       | Contains `goal_position` `float64[3]`             |

**Source**: `smarts/env/utils/observation_conversion.py` lines 527-645

### Events

**Access**: `obs["agent-id"]["events"]`

| Key                        | Type  | Description                        |
|----------------------------|-------|------------------------------------|
| `collisions`               | `int` | 1 if collision occurred            |
| `off_road`                 | `int` | 1 if vehicle is off-road           |
| `off_route`                | `int` | 1 if vehicle deviated from route   |
| `on_shoulder`              | `int` | 1 if on road shoulder              |
| `wrong_way`                | `int` | 1 if going wrong direction         |
| `not_moving`               | `int` | 1 if vehicle stalled               |
| `reached_goal`             | `int` | 1 if mission goal reached          |
| `reached_max_episode_steps`| `int` | 1 if episode step limit hit        |

---

## 3. Waypoint Paths

### Structure

**Access**: `obs["agent-id"]["waypoint_paths"]`

The waypoint paths dict contains data for **multiple candidate lane paths**
ahead of the vehicle. Default shape: `(num_paths, num_waypoints_per_path)` padded
to `_WAYPOINT_SHP = (12, 80)`.

| Key           | Shape              | Type       | Description                                  |
|---------------|--------------------|------------|----------------------------------------------|
| `position`    | `(12, 80, 3)`      | `float64`  | World position `[x, y, z]` per waypoint      |
| `heading`     | `(12, 80)`         | `float32`  | SMARTS heading at each waypoint               |
| `lane_id`     | `(12, 80)`         | `string`   | Lane identifier per waypoint                  |
| `lane_index`  | `(12, 80)`         | `int8`     | Lane index per waypoint                       |
| `lane_width`  | `(12, 80)`         | `float32`  | Lane width in meters                          |
| `lane_offset` | `(12, 80)`         | `float32`  | Longitudinal offset along lane                |
| `speed_limit` | `(12, 80)`         | `float32`  | Speed limit in m/s                            |

**Source**: `smarts/env/utils/observation_conversion.py` → `_format_waypoint_paths()` (line 94)

### Zero Padding

SMARTS pads all paths to the fixed shape `(12, 80)`. Unused entries are filled with zeros.
**You must filter these out** before using path data:

```python
non_zero_mask = ~np.all(path[:, :2] == 0.0, axis=1)
path = path[non_zero_mask]
```

### Waypoint Object (Internal)

**Source**: `smarts/core/road_map.py` → `class Waypoint` (line 790)

```python
@dataclass(frozen=True)
class Waypoint:
    pos: np.ndarray       # 2D point [x, y] on lane center
    heading: Heading       # SMARTS heading at this point
    lane_id: str
    lane_width: float      # meters
    speed_limit: float     # m/s
    lane_index: int        # 0 = rightmost lane
    lane_offset: float     # longitudinal distance along lane
```

Note: `pos` is 2D internally, but `position` in the dict observation is 3D (z appended).

### Path Selection Strategy

When multiple paths exist (multi-lane road, junctions), select by:

1. **Same-lane priority** — prefer paths matching `ego_vehicle_state["lane_index"]`
2. **Score** = `distance_weight × closest_dist + heading_weight × heading_error`
3. **Forward slice** — only use waypoints from closest point onwards

---

## 4. Action Spaces

### `ActionSpaceType.Continuous` (Recommended for custom controllers)

**Source**: `smarts/core/controllers/__init__.py` line 94-99

```python
vehicle.control(
    throttle=np.clip(action[0], 0.0, 1.0),
    brake=np.clip(action[1], 0.0, 1.0),
    steering=np.clip(action[2], -1, 1),
)
```

| Index | Name     | Range     | Description                    |
|-------|----------|-----------|--------------------------------|
| 0     | throttle | `[0, 1]`  | Throttle force                 |
| 1     | brake    | `[0, 1]`  | Brake force                    |
| 2     | steering | `[-1, 1]` | **+1 = RIGHT turn, -1 = LEFT turn** |

> ⚠️ **The steering convention is: positive = right turn, negative = left turn.**
> This is confirmed by `_apply_steering()` in `chassis.py:796` which negates the input,
> and the `steering` property readback comment at line 544.

### Other Action Spaces (for reference)

| ActionSpaceType     | Format                                      |
|---------------------|---------------------------------------------|
| `ActuatorDynamic`   | `(throttle, brake, steering)` with dynamics  |
| `Lane`              | `"keep_lane"`, `"slow_down"`, etc.          |
| `LaneWithContinuousSpeed` | `(speed, lane_change_delta)`          |
| `Trajectory`        | `(x_coords[], y_coords[], headings[], speeds[])` |
| `TargetPose`        | `(x, y, heading, time_delta)`               |
| `Direct`            | `speed` or `(linear_accel, angular_vel)`    |

---

## 5. Key Utility Functions

All in `smarts/core/utils/core_math.py`.

### `radians_to_vec(radians) → np.ndarray`

Converts SMARTS heading to a 2D unit direction vector.

```python
# Internal: angle = (radians + π/2) % (2π)
# Returns:  (cos(angle), sin(angle))

radians_to_vec(0)     # → [0, 1]  (North = +Y)
radians_to_vec(-π/2)  # → [1, 0]  (East  = +X)
radians_to_vec(π/2)   # → [-1, 0] (West  = -X)
radians_to_vec(π)     # → [0, -1] (South = -Y)
```

**Use this whenever you need the direction a vehicle/waypoint is facing.**

### `vec_to_radians(v) → float`

Converts a 2D direction vector to SMARTS heading. Inverse of `radians_to_vec`.

```python
vec_to_radians([0, 1])   # → 0    (North)
vec_to_radians([1, 0])   # → -π/2 (East)
vec_to_radians([-1, 0])  # → π/2  (West)
```

### `min_angles_difference_signed(first, second) → float`

Returns the minimum signed difference between two angles in radians.

### `position_to_ego_frame(position, ego_position, ego_heading) → [x, y, z]`

Transforms a world-frame position into the ego vehicle's local frame where:
- Ego position = origin
- Ego heading direction = positive X-axis

---

## 6. Vehicle Physics (Ackermann Chassis)

**Source**: `smarts/core/chassis.py` → `class AckermannChassis`

The vehicle uses **Ackermann steering geometry** with a bullet physics simulation.

### Key Properties

| Property              | Description                              |
|-----------------------|------------------------------------------|
| `_wheel_base_length`  | Distance between front and rear axles    |
| `_max_steering`       | Maximum steering wheel angle (720° = 2 full rotations) |
| `_steering_gear_ratio`| Gear ratio from steering wheel to tire angle |
| `_max_torque`         | Maximum throttle torque                  |
| `_max_btorque`        | Maximum brake torque                     |

### Steering Internals

```python
def _apply_steering(self, steering):
    # Ackermann geometry — note the NEGATION
    targetPositions = [
        -steering * self._max_steering * (1 / self._steering_gear_ratio),
        -steering * self._max_steering * (1 / self._steering_gear_ratio),
    ]
```

The negation means: `steering=+1` → negative joint angle → **right turn**.

### Speed

```python
@property
def speed(self) -> float:
    """Returns speed in m/s."""
    velocity, _ = np.array(self._client.getBaseVelocity(self._bullet_id))
    return math.sqrt(velocity.dot(velocity))
```

Speed is the **magnitude** of the velocity vector (always positive, scalar).

### Default Timestep

SMARTS default simulation timestep is **0.1 seconds** (10 Hz).
If your PID or controller uses `dt`, match it to this value.

---

## 7. Environment Setup

### Minimal Setup for Custom Controller

```python
import gymnasium as gym
from smarts.core.agent_interface import AgentInterface, DoneCriteria
from smarts.core.controllers import ActionSpaceType
from smarts.sstudio.scenario_construction import build_scenarios

scenario_dir = "smarts_repo/scenarios/sumo/loop"
build_scenarios(scenarios=[scenario_dir])

agent_interfaces = {
    "agent-007": AgentInterface(
        max_episode_steps=1000,
        waypoint_paths=True,
        neighborhood_vehicle_states=True,
        action=ActionSpaceType.Continuous,
        done_criteria=DoneCriteria(
            collision=False,   # Set True in production
            off_road=False,    # Set True in production
            off_route=False,
            on_shoulder=False,
            wrong_way=False,
            not_moving=False,
        ),
    )
}

env = gym.make(
    "smarts.env:hiway-v1",
    scenarios=[scenario_dir],
    agent_interfaces=agent_interfaces,
    headless=False,  # True for no visualization
)

obs, _ = env.reset()
```

### DoneCriteria

Set all to `False` during development to prevent premature episode termination.
Re-enable `collision=True` and `off_road=True` once the controller is working.

### Envision Visualization

- Runs at `http://localhost:8081` when `headless=False`
- If it becomes unresponsive after a crash, kill lingering processes:
  ```bash
  pkill -f envision
  pkill -f smarts
  ```

---

## 8. Bugs We Found & How We Fixed Them

### Bug #1 — CRITICAL: Wrong `alpha` angle in Pure Pursuit

**Problem**: `alpha = np.arctan2(dy, dx) - ego_heading`

`arctan2(dy, dx)` returns a math angle (0=East). `ego_heading` is SMARTS heading (0=North).
Subtracting values in different reference frames produces wrong steering.

**Example**: Vehicle facing North (heading=0), target straight ahead at (0, 5):
- `atan2(5, 0) = π/2`
- Wrong: `alpha = π/2 - 0 = π/2` → hard left turn for straight-ahead target!
- Correct: `alpha = 0`

**Fix**: Compute alpha using the heading direction vector (convention-agnostic):

```python
heading_vec = radians_to_vec(ego_heading)
alpha = np.arctan2(
    heading_vec[0] * dy - heading_vec[1] * dx,  # cross product
    heading_vec[0] * dx + heading_vec[1] * dy,  # dot product
)
```

**File**: `pure_pursuit_controller.py` → `compute_steering()`

---

### Bug #2 — CRITICAL: Wrong Steering Sign

**Problem**: `steering_normalized = np.clip(steering_angle / 0.35, -1.0, 1.0)`

Pure pursuit outputs positive `steering_angle` for "turn left". But SMARTS uses
positive steering = **right turn**. The sign must be negated.

**Fix**:
```python
steering_normalized = np.clip(-steering_angle / 0.35, -1.0, 1.0)
```

**File**: `pure_pursuit_controller.py` → `compute_steering()`

---

### Bug #3 — MODERATE: Wrong Heading Comparison in Path Selection

**Problem**: 
```python
path_heading = np.arctan2(dy, dx)          # math angle (0=East)
heading_error = abs(normalize_angle(path_heading - ego_heading))  # SMARTS heading (0=North)
```

Same convention mismatch as Bug #1, applied to path scoring.

**Fix**: Convert to SMARTS heading before comparing:
```python
path_heading = np.arctan2(dy, dx) - np.pi / 2
heading_error = abs(normalize_angle(path_heading - ego_heading))
```

**File**: `utils.py` → `select_best_path()`

---

### Bug #4 — MINOR: Debug Forward Projection

**Problem**: Used `cos/sin(ego_heading)` directly, treating SMARTS heading as math angle.

**Fix**: Use `radians_to_vec(ego_heading)` instead.

**File**: `run_pure_pursuit.py` (debug output only)

---

## 9. Rules & Gotchas for Future Work

### The Golden Rule

> **Never use `cos(heading)` or `sin(heading)` directly with a SMARTS heading.**
> Always use `radians_to_vec(heading)` to get the direction vector.

### Angle Comparison Checklist

When comparing two angles, make sure both are in the same convention:

| If you have...            | Convert with...                         |
|---------------------------|-----------------------------------------|
| `arctan2(dy, dx)` result  | Subtract `π/2` to get SMARTS heading    |
| Direction vector `[dx, dy]`| Use `vec_to_radians([dx, dy])`          |
| SMARTS heading             | Use directly with other SMARTS headings |
| Need direction vector      | Use `radians_to_vec(heading)`           |

### Computing Signed Angle Between Heading and Target

The safest pattern (no convention conversion needed):

```python
heading_vec = radians_to_vec(heading)
dx, dy = target_x - ego_x, target_y - ego_y
angle = np.arctan2(
    heading_vec[0] * dy - heading_vec[1] * dx,  # cross (sin)
    heading_vec[0] * dx + heading_vec[1] * dy,  # dot (cos)
)
# angle > 0 → target is to the LEFT
# angle < 0 → target is to the RIGHT
```

### Steering Direction

```
SMARTS steering: +1 = RIGHT turn, -1 = LEFT turn
Pure pursuit:    positive alpha (target left) → positive steering_angle
Therefore:       always NEGATE pure pursuit output for SMARTS
```

### Common Pitfalls

1. **Don't mix `atan2` with SMARTS heading** — they differ by π/2
2. **Don't forget to negate steering** — SMARTS is +right, most textbooks are +left
3. **Waypoints are zero-padded** — always filter with `~np.all(path[:, :2] == 0.0, axis=1)`
4. **Waypoint `pos` is 2D** internally but **3D in dict observations** — use `[:, :2]` or `[:, 0]`/`[:, 1]`
5. **Speed is always positive** (scalar magnitude) — no direction info
6. **PID dt must match simulation timestep** — SMARTS default is 0.1s
7. **`DoneCriteria` all False for debugging** — prevents early episode termination

---

## 10. File Reference

### Core Controller Files

| File                        | Purpose                                              |
|-----------------------------|------------------------------------------------------|
| `pure_pursuit_controller.py`| Pure Pursuit lateral controller                      |
| `pid_controller.py`         | PID longitudinal speed controller                    |
| `utils.py`                  | Path selection, ego state extraction, lateral error   |
| `run_pure_pursuit.py`       | Main loop: env setup, control loop, metrics, plotting |

### SMARTS Source Files (Key References)

| File                                        | What to find there                       |
|---------------------------------------------|------------------------------------------|
| `smarts/core/coordinates.py`                | `Heading` class, `Pose` class            |
| `smarts/core/utils/core_math.py`            | `radians_to_vec`, `vec_to_radians`       |
| `smarts/core/controllers/__init__.py`       | Action space handling, `perform_action`   |
| `smarts/core/chassis.py`                    | `AckermannChassis.control()`, steering    |
| `smarts/core/road_map.py`                   | `Waypoint` dataclass                     |
| `smarts/env/utils/observation_conversion.py`| Observation dict format, shapes, padding  |
| `smarts/env/custom_observations.py`         | Example of parsing dict observations      |
| `smarts/core/agent_interface.py`            | `AgentInterface`, `DoneCriteria`          |
