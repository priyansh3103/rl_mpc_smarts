# Policy Evaluation Guide — Hierarchical Driving

> Complete guide to understanding trained policy architecture and testing across different scenarios.

---

## Quick Start

### Evaluate on Multiple Scenarios

```bash
# Test on loop, intersections, figure_eight (2 episodes each)
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios loop intersections figure_eight \
    --episodes 2 \
    --headless

# With visualization for figure_eight
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios figure_eight \
    --episodes 1

# Save results to JSON
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios loop intersections merge cloverleaf \
    --episodes 3 \
    --save-results evaluation_results.json

# List all available scenarios
python evaluate_scenarios.py --list-scenarios
```

---

## Architecture Overview

### Hierarchy Levels

```
┌─────────────────────────────────────────────────────────────────┐
│                     RL POLICY (PPO)                             │
│  Input:  12-dim normalized observation                          │
│  Output: Discrete action {keep_lane, change_left, change_right, │
│          slow_down, speed_up}                                   │
│  Frequency: Every ACTION_REPEAT steps (2 Hz default, 5 steps)   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                  BEHAVIOR PLANNER                               │
│  Input:  High-level action (RL decision)                        │
│  Output: Waypoint path + target speed                           │
│  Function: Actions → Tactical decisions                         │
│  - keep_lane: Use current lane path                             │
│  - change_left: Shift to left lane gradually                    │
│  - change_right: Shift to right lane gradually                  │
│  - slow_down: Reduce target speed                               │
│  - speed_up: Increase target speed                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
    ┌────────────────┐           ┌──────────────────┐
    │  PURE PURSUIT  │           │  PID CONTROLLER  │
    ├────────────────┤           ├──────────────────┤
    │ Input: Path    │           │ Input: Speed ref │
    │ Output: Δθ     │           │ Output: a        │
    │ Function:      │           │ Function:        │
    │ Steering to    │           │ Throttle/brake   │
    │ track waypoints│           │ to match speed   │
    └────────┬───────┘           └────────┬─────────┘
             │                           │
             └───────────────┬───────────┘
                             │ (Combined)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│           SMARTS CONTINUOUS ACTION SPACE                        │
│  Output: [throttle, brake, steering] all ∈ [-1, 1]             │
│  Executed by vehicle physics simulation                         │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow Example

**Step 1: RL Policy Observes**
```python
obs = [
    ego_x, ego_y,           # Position (normalized)
    ego_speed,              # Speed (normalized)
    ego_heading,            # Heading (normalized)
    left_lane_dist,         # Lateral distance to left lane edge
    right_lane_dist,        # Lateral distance to right lane edge
    left_ahead_dist,        # Distance to car ahead in left lane
    left_behind_dist,       # Distance to car behind in left lane
    center_ahead_dist,      # Distance to car ahead in center (current)
    center_behind_dist,     # Distance to car behind in center
    right_ahead_dist,       # Distance to car ahead in right lane
    right_behind_dist,      # Distance to car behind in right lane
    target_speed,           # Current target speed (normalized)
]
```

**Step 2: RL Policy Decides**
```python
action = model.predict(obs)  # Returns discrete action 0-4
# 0 = keep_lane
# 1 = change_left
# 2 = change_right
# 3 = slow_down
# 4 = speed_up
```

**Step 3: Behavior Planner Executes**
```python
if action == 0:  # keep_lane
    waypoints = get_current_lane_path()
    target_speed = current_speed  # No change
elif action == 1:  # change_left
    waypoints = plan_lane_change_to(LEFT)  # Smooth curve to left lane
    target_speed = current_speed
elif action == 3:  # slow_down
    waypoints = get_current_lane_path()
    target_speed -= 2.0  # Reduce by 2 m/s
# ... etc
```

**Step 4-5: Controllers Compute Low-Level Actions**
```python
# Pure Pursuit computes steering angle for path
steering = pure_pursuit.compute_steering(
    ego_x, ego_y, ego_heading, ego_speed,
    path_x, path_y
)

# PID computes acceleration for target speed
accel = pid.step(current_speed, target_speed)

# Combine: steering_action, throttle, brake from accel
action_smarts = [throttle, brake, steering_action]
```

**Step 6: SMARTS Executes**
```python
obs, reward, done, _ = env.step(action_smarts)
# Vehicle moves in simulation
# Repeat at next RL decision point (after ACTION_REPEAT simulation steps)
```

---

## RL Observation Space

The 12-dimensional observation vector is **normalized** to [-1, 1] for training stability:

| Index | Feature | Meaning | Normalization |
|-------|---------|---------|---|
| 0 | `ego_x` | Position (global X) | Relative to lane center, normalized by lane width |
| 1 | `ego_y` | Position (global Y) | Relative to lane center, normalized by lane width |
| 2 | `ego_speed` | Velocity magnitude | Normalized by speed limit (13.89 m/s) |
| 3 | `ego_heading` | Heading angle | In radians [-π, π], normalized |
| 4-5 | `left_lane_dist` | Lateral position | Distance to left lane edge (-1 = far left, +1 = far right) |
| 5-6 | `right_lane_dist` | Lateral position | Same as left_lane_dist |
| 7-8 | `*_ahead_dist` | Longitudinal distance to vehicle ahead | Normalized by MAX_DETECT_DIST (50m) |
| 9-10 | `*_behind_dist` | Longitudinal distance to vehicle behind | Normalized by MAX_DETECT_DIST |
| 11 | `target_speed` | Current planned speed | Normalized by speed limit |

---

## Behavior Planner Action Mapping

### Action 0: `KEEP_LANE`
- **Behavior**: Maintain current lane and speed
- **Planner Output**: Current lane waypoints, same target speed
- **Use Case**: Straightaway, no traffic

### Action 1: `CHANGE_LEFT`
- **Behavior**: Move to left lane (1 lane only, not instantaneous)
- **Planner Output**: Smooth curve path from current lane to left, increment target speed slightly
- **Use Case**: Ahead vehicle too slow, want faster lane

### Action 2: `CHANGE_RIGHT`
- **Behavior**: Move to right lane
- **Planner Output**: Smooth curve path from current lane to right, same target speed
- **Use Case**: Make room for faster vehicles, conservative driving

### Action 3: `SLOW_DOWN`
- **Behavior**: Reduce speed (emergency or caution)
- **Planner Output**: Current lane waypoints, decrease target speed by 2 m/s
- **Use Case**: Obstacle ahead or safety margin too small

### Action 4: `SPEED_UP`
- **Behavior**: Increase speed (accelerate)
- **Planner Output**: Current lane waypoints, increase target speed by 1 m/s (capped at SPEED_LIMIT)
- **Use Case**: Merge, overtake, or merge into faster traffic

---

## Available Scenarios

### Simple Scenarios
| Scenario | Complexity | Use Case | Notes |
|----------|---|---|---|
| `straight` | ⭐ | Highway baseline | Single straight road, good for controller testing |
| `loop` | ⭐ | Simple navigation | Circular track, tests turning + steady-state |
| `loop_no_traffic` | ⭐ | Baseline (no other cars) | Same as loop but no traffic |

### Intermediate Scenarios
| Scenario | Complexity | Use Case | Features |
|----------|---|---|---|
| `figure_eight` | ⭐⭐ | Curve navigation | 8-shaped path, tests path following |
| `merge` | ⭐⭐ | Merging behavior | Merge scenario, tests coordination |
| `vehicle_following` | ⭐⭐ | Car-following policy | Single leader vehicle ahead |

### Complex Scenarios
| Scenario | Complexity | Use Case | Features |
|----------|---|---|---|
| `intersections` | ⭐⭐⭐ | Traffic coordination | Intersection crossing, traffic lights |
| `cloverleaf` | ⭐⭐⭐ | Complex routing | Cloverleaf interchange, multiple routes |
| `zoo_intersection` | ⭐⭐⭐ | Multi-agent | Multiple agents, intersection |
| `minicity` | ⭐⭐⭐⭐ | Urban driving | Mini city with multiple roads, traffic |

---

## Evaluation Metrics

When evaluating a scenario, the script tracks:

### Per-Episode Metrics
- **Episode Length** (steps): How long before done
- **Cumulative Reward**: Sum of rewards (higher = better)
- **Completion**: Whether episode reached max_steps

### Aggregated Metrics
- **Avg. Episode Length**: Average steps across episodes
- **Avg. Episode Reward**: Average cumulative reward
- **Completion Rate**: Fraction of episodes that completed (didn't terminate early)

### Interpretation

```
✓ COMPLETED | Steps: 500, Reward: 45.33
  → Episode ran full 500 steps, good trajectory

○ ENDED | Steps: 283, Reward: -12.45
  → Episode terminated early (collision/off-road), negative reward
  
Avg Episode Length: 450 steps  →  Policy stays alive ~90% of max
Avg Episode Reward: 20.1       →  Reasonable rewards (depends on reward function)
Completion Rate: 80%           →  Succeeds 4 out of 5 tries
```

---

## Usage Examples

### Example 1: Quick Test on Loop

```bash
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios loop \
    --episodes 1 \
    --max-steps 300
```

**Output:**
```
================================================================================
                                LOOP
================================================================================
Model: ppo_highway_final.zip
Episodes: 1, Max steps: 300
Headless: False

✓ Model loaded: ppo_highway_final.zip
✓ Environment created: loop

Episode 1/1... ✓ COMPLETED | Steps: 300, Reward: 42.15

Summary:
  Avg. Episode Length: 300.0 steps
  Avg. Episode Reward: 42.15
  Completion Rate: 100.0%
```

---

### Example 2: Systematic Evaluation (All Simple Scenarios)

```bash
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios straight loop vehicle_following \
    --episodes 3 \
    --headless \
    --save-results baseline_metrics.json
```

---

### Example 3: Stress Test on Complex Scenarios

```bash
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios intersections cloverleaf minicity \
    --episodes 5 \
    --max-steps 1000 \
    --headless
```

---

## Debugging Policy Behavior

### Check observation distribution
```python
from hierarchical_env import HierarchicalDrivingEnv
env = HierarchicalDrivingEnv(scenario_dir="smarts_repo/scenarios/sumo/loop")
obs, _ = env.reset()
print("Observation range:", obs.min(), obs.max())
print("Observation:", obs)
```

### Log actions taken
```python
model = PPO.load("ppo_highway_final.zip")
for step in range(10):
    action, _ = model.predict(obs, deterministic=True)
    print(f"Step {step}: Action {action} ({['keep', 'left', 'right', 'slow', 'fast'][action]})")
    obs, _, _, _, _ = env.step(int(action))
```

### Monitor raw SMARTS action output
```python
# In hierarchical_env.py, add print to step():
# print(f"SMARTS action: {action_smarts}")
```

---

## Extending to New Scenarios

### Create custom scenario
```python
# smarts_repo/scenarios/sumo/your_scenario/scenario.py
from smarts.sstudio.genscenario import gen_scenario

# Define your scenario here
```

Then evaluate:
```bash
python evaluate_scenarios.py \
    --model ppo_highway_final.zip \
    --scenarios your_scenario
```

---

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| `FileNotFoundError: Model not found` | Wrong model path | Check model exists: `ls ppo_highway_final.zip` |
| `Failed to create environment` | Scenario path wrong | List scenarios: `python evaluate_scenarios.py --list-scenarios` |
| `Episode always ends at step 1` | Observation/action mismatch | Check `HierarchicalDrivingEnv` observation shape |
| `Policy plays randomly` | Model corrupted or untrained | Retrain: `python train_rl.py` |
| `Low completion rate (<50%)` | Policy not generalized to scenario | Train on that scenario specifically |

---

## Performance Baselines

Expected metrics (rough estimates based on training):

| Scenario | Avg Length | Avg Reward | Completion |
|----------|---|---|---|
| straight | 450+ | 50+ | >90% |
| loop | 400+ | 40+ | >85% |
| figure_eight | 350+ | 30+ | >75% |
| merge | 300+ | 20+ | >60% |
| intersections | 250+ | 10+ | >50% |
| minicity | 200+ | 0+ | >30% |

**Note**: These vary based on reward function setup and policy training iterations.

---

## Next Steps

1. **Evaluate on all scenarios** to find generalization gaps
2. **Identify failure modes** (where does policy struggle?)
3. **Retrain on challenging scenarios** to improve robustness
4. **Combine with MPC** for hybrid control (RL + MPC trajectory tracking)

