# SMARTS Quick Start Guide

## 30-Second Setup

```bash
cd ~/Desktop/Priyansh_smarts
source smarts_env/bin/activate
python run_smarts.py
```

**Expected output:**
- Environment loading messages
- Simulation steps showing position, speed, heading
- Run completes with final statistics

---

## What's Included

| File | Purpose |
|------|---------|
| `smarts_env/` | Python virtual environment with all packages |
| `run_smarts.py` | **Minimal working example** - start here! |
| `test_smarts.py` | Installation verification script |
| `smarts_repo/` | SMARTS source code + scenarios |
| `README.md` | Detailed setup guide |
| `SMARTS_USAGE.md` | API reference and examples |
| `DEBUG_CHECKLIST.md` | Troubleshooting guide |

---

## Basic Usage

### 1. Run Example Simulation
```bash
source smarts_env/bin/activate
python run_smarts.py
```

### 2. Modify Agent Behavior
Edit `run_smarts.py` - function `simple_agent_action()`:

```python
def simple_agent_action(obs_dict):
    ego = obs_dict.get('ego_vehicle_state', {})
    pos = ego.get('position', [0, 0])
    heading = ego.get('heading', 0)
    speed = ego.get('speed', 0)
    
    # YOUR LOGIC HERE
    # Return (target_x, target_y, target_heading, duration)
    
    return (pos[0] + 10, pos[1], heading, 2.0)
```

### 3. Change Scenario
Edit line in `run_smarts.py` (around line 75):

```python
# Current:
local_scenarios = Path(".../scenarios/sumo/loop")

# Change to:
local_scenarios = Path(".../scenarios/sumo/straight")
# Or: intersection, merge, figure_eight, etc.
```

### 4. Add More Agents
Edit `create_agent_interfaces()` function:

```python
return {
    "agent-001": AgentInterface(...),
    "agent-002": AgentInterface(...),  # Add this
    "agent-003": AgentInterface(...),  # And this
}
```

Edit step loop:
```python
actions = {
    "agent-001": simple_agent_action(obs["agent-001"]),
    "agent-002": simple_agent_action(obs["agent-002"]),
    "agent-003": simple_agent_action(obs["agent-003"]),
}
obs, reward, terminated, truncated, info = env.step(actions)
```

---

## Understanding Outputs

### Simulation Output
```
Step   0 | Pos: ( 178.41,   85.64) | Speed:   0.15 m/s | Heading:   1.10 rad | Reward:   0.291
Step  10 | Pos: ( 176.00,   87.27) | Speed:   0.15 m/s | Heading:   1.10 rad | Reward:   0.289
```

- **Pos**: World (x, y) coordinates in meters
- **Speed**: Vehicle velocity in m/s
- **Heading**: Yaw angle in radians [-π, π]
- **Reward**: Step reward value

### Final Statistics
```
Episode reward: 23.36
Total steps: 100
```

---

## Key Concepts

### Observation (What the Agent Sees)
```python
obs["agent-007"] = {
    "ego_vehicle_state": {
        "position": [x, y],
        "heading": angle,
        "speed": velocity,
        ...
    },
    "neighborhood_vehicle_states": [...],  # Nearby vehicles
    "events": {...},  # Collisions, off-road, etc.
    ...
}
```

### Action (What the Agent Does)
```python
action = (target_x, target_y, target_heading, duration)
```
The environment's controller reaches the target position in the specified duration.

### Reward (How Well It's Doing)
Default: ~0.3/second of smooth driving. Customize for your task.

---

## Common Tasks

### Print Detailed Observation
```python
obs, _ = env.reset()
import json

# Pretty print observation keys
ego = obs["agent-007"]
print("Available observations:")
for key in ego:
    print(f"  - {key}")

# Check specific value
print(f"\nEgo position: {ego['ego_vehicle_state']['position']}")
print(f"Speed: {ego['ego_vehicle_state']['speed']} m/s")
```

### Record After Running  
```python
import csv

with open("trajectory.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "x", "y", "speed", "heading"])
    
    obs, _ = env.reset()
    for step in range(100):
        ego = obs["agent-007"]["ego_vehicle_state"]
        writer.writerow([
            step,
            ego["position"][0],
            ego["position"][1],
            ego["speed"],
            ego["heading"],
        ])
        # ... step ...
```

### Test Different Agent Policies
```python
def random_action(obs):
    """Random TargetPose action."""
    ego = obs['ego_vehicle_state']
    import random
    target_x = ego['position'][0] + random.uniform(-5, 5)
    target_y = ego['position'][1] + random.uniform(-5, 5)
    heading = ego['heading']
    return (target_x, target_y, heading, random.uniform(1, 3))

def straight_policy(obs):
    """Drive straight."""
    ego = obs['ego_vehicle_state']
    pos = ego['position']
    heading = ego['heading']
    return (pos[0] + 10, pos[1], heading, 2.0)

def follow_lane(obs):
    """Follow current lane (no steering change)."""
    ego = obs['ego_vehicle_state']
    pos = ego['position']
    heading = ego['heading']
    return (pos[0] + 5, pos[1], heading, 1.0)
```

---

## Performance Tips

1. **Faster testing**: Use `headless=True` (already set)
2. **Disable unused observations**: Edit `AgentInterface` 
3. **Increase timestep**: `fixed_timestep_sec=0.5` instead of 0.1
4. **Fewer agents**: Remove traffic via scenario config
5. **Shorter episodes**: Reduce `max_episode_steps`

---

## Troubleshooting

### Episode ends immediately
✓ Already fixed in `run_smarts.py` - done criteria disabled

### Slow simulation
→ See **DEBUG_CHECKLIST.md** section "Slow Execution"

### Import errors
→ Run: `source smarts_env/bin/activate`

### Action errors
→ See **SMARTS_USAGE.md** - Actions section

### More help
→ See **DEBUG_CHECKLIST.md** or **README.md**

---

## Next Steps

1. **Understand the API**: Read [SMARTS_USAGE.md](SMARTS_USAGE.md)
2. **Implement your policy**: Modify `simple_agent_action()`
3. **Collect data**: Log observations to CSV/database
4. **Train RL agent**: Use observations as input to neural network
5. **Visualize**: Create GIF/video from trajectories

---

## Example: Simple RL Loop

```python
import numpy as np

def train_episode(env, policy_network):
    """Run one episode and collect experience."""
    obs, _ = env.reset()
    episode_data = []
    
    for step in range(100):
        # Get observations
        agent_obs = obs["agent-007"]
        ego_state = agent_obs['ego_vehicle_state']
        
        # Create feature vector
        features = np.array([
            ego_state['position'][0],
            ego_state['position'][1],
            ego_state['speed'],
            ego_state['heading'],
        ])
        
        # Use network to predict action
        action_params = policy_network.predict(features)
        action = tuple(action_params)
        
        # Take step
        obs, reward, terminated, truncated, info = env.step({"agent-007": action})
        
        # Store experience
        episode_data.append({
            'obs': features,
            'action': action,
            'reward': reward["agent-007"],
        })
        
        if terminated["agent-007"] or truncated["agent-007"]:
            break
    
    return episode_data

# Run training loop
for episode in range(10):
    data = train_episode(env, policy_net)
    # Update policy_net with data...
    print(f"Episode {episode}: {len(data)} steps")
```

---

## Resources

- **SMARTS Repo**: `smarts_repo/` (local copy)
- **Examples**: `smarts_repo/examples/`
- **Scenarios**: `smarts_repo/scenarios/`
- **Docs**: [Online docs](https://smarts.readthedocs.io/)

---

Happy simulating! 🚗

Questions? Check `DEBUG_CHECKLIST.md` or `SMARTS_USAGE.md`.

Generated: May 2026
