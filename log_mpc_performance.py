#!/usr/bin/env python
"""
Log detailed MPC performance metrics to understand why it goes off-road.
"""

import numpy as np
import time
import gymnasium as gym
from pathlib import Path
import json

from mpc_controller import (
    extract_state,
    get_reference,
    mpc_controller,
    convert_to_smarts_action,
    N, DT
)

from smarts.core.agent_interface import AgentInterface, DoneCriteria
from smarts.core.controllers import ActionSpaceType
from smarts.sstudio.scenario_construction import build_scenarios


def run_with_metrics(max_steps=300, headless=True):
    """Run MPC and log detailed performance metrics."""
    
    print("\n" + "="*100)
    print("MPC PERFORMANCE LOGGING".center(100))
    print("="*100)
    
    scenario_dir = Path("smarts_repo/scenarios/sumo/loop_no_traffic")
    build_scenarios(scenarios=[str(scenario_dir)])
    
    agent_interfaces = {
        "agent-007": AgentInterface(
            max_episode_steps=1000,
            waypoint_paths=True,
            neighborhood_vehicle_states=True,
            action=ActionSpaceType.Continuous,
            done_criteria=DoneCriteria(
                collision=False,
                off_road=False,
                off_route=False,
                on_shoulder=False,
                wrong_way=False,
                not_moving=False,
            ),
        )
    }
    
    env = gym.make(
        "smarts.env:hiway-v1",
        scenarios=[str(scenario_dir)],
        agent_interfaces=agent_interfaces,
        headless=headless,
    )
    
    # Metrics logging
    logs = {
        'steps': [],
        'position': [],           # [x, y]
        'velocity': [],           # [vx, vy, speed]
        'heading': [],            # theta
        'ref_position': [],       # [x_ref[0], y_ref[0]] - next waypoint
        'ref_heading': [],        # theta_ref[0]
        'tracking_error': [],     # distance from current pos to next ref waypoint
        'heading_error': [],      # theta - theta_ref[0]
        'acceleration': [],       # MPC output
        'steering': [],           # MPC output
        'throttle': [],           # SMARTS action
        'brake': [],              # SMARTS action
        'steering_action': [],    # SMARTS action
        'reward': [],
        'off_road': [],
        'events': [],
    }
    
    print(f"\n[RUN] Starting {max_steps}-step simulation with detailed logging...")
    print("-" * 100)
    print(f"{'Step':>4} | {'X':>8} | {'Y':>8} | {'V':>6} | {'θ':>6} | {'Err':>6} | "
          f"{'ΔT':>6} | {'A':>6} | {'δ':>6} | {'Offset':>6} | {'Off-Road':>7}")
    print("-" * 100)
    
    obs, _ = env.reset()
    
    # STEP 1: VERIFY INITIAL SPEED
    agent_obs_init = obs.get("agent-007", {})
    ego_init = agent_obs_init.get('ego_vehicle_state', {})
    initial_speed = ego_init.get('speed', 0)
    print(f"\n*** INITIAL SPEED: {initial_speed:.2f} m/s ***\n")
    
    for step in range(max_steps):
        agent_obs = obs.get("agent-007", {})
        
        # Extract state
        state = extract_state(agent_obs)
        x, y, v, theta = state
        
        # STEP 2: LOG SPEED EVERY FEW STEPS
        if step < 10 or step % 5 == 0:
            print(f"Step {step}: speed = {v:.2f} m/s")
        
        # Get reference (now returns 4-tuple including v_ref)
        x_ref, y_ref, theta_ref, v_ref = get_reference(agent_obs, N)
        x_ref_next = x_ref[0]
        y_ref_next = y_ref[0]
        theta_ref_next = theta_ref[0]
        
        # Solve MPC with 4-tuple reference trajectory
        control = mpc_controller(state, (x_ref, y_ref, theta_ref, v_ref))
        a_opt, delta_opt = control
        
        # STEP 2: VERIFY MPC RESPONSE - CHECK SATURATION
        is_a_saturated = abs(a_opt) > 2.99  # Very close to -3 limit
        is_delta_saturated = abs(delta_opt) > 0.49  # Very close to ±0.5 limit
        if step < 15:  # First 15 steps
            print(f"  Step {step}: a={a_opt:+.3f} {'[SATURATED]' if is_a_saturated else ''} | "
                  f"δ={delta_opt:+.3f} rad {'[SATURATED]' if is_delta_saturated else ''}")
        
        # Convert to SMARTS action
        action = convert_to_smarts_action(a_opt, delta_opt)
        throttle, brake, steering = action
        
        # Compute tracking errors
        tracking_error = np.sqrt((x - x_ref_next)**2 + (y - y_ref_next)**2)
        heading_error = theta - theta_ref_next
        # Normalize heading error to [-pi, pi]
        while heading_error > np.pi:
            heading_error -= 2*np.pi
        while heading_error < -np.pi:
            heading_error += 2*np.pi
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step({"agent-007": action})
        agent_reward = reward.get("agent-007", 0)
        
        # Check events
        events = agent_obs.get('events', {})
        off_road = events.get('off_road', False)
        
        # Log metrics
        logs['steps'].append(step)
        logs['position'].append([x, y])
        logs['velocity'].append([0, 0, v])  # We only have speed, not vx/vy
        logs['heading'].append(theta)
        logs['ref_position'].append([x_ref_next, y_ref_next])
        logs['ref_heading'].append(theta_ref_next)
        logs['tracking_error'].append(tracking_error)
        logs['heading_error'].append(heading_error)
        logs['acceleration'].append(a_opt)
        logs['steering'].append(delta_opt)
        logs['throttle'].append(float(throttle))
        logs['brake'].append(float(brake))
        logs['steering_action'].append(float(steering))
        logs['reward'].append(agent_reward)
        logs['off_road'].append(off_road)
        logs['events'].append({
            'collision': events.get('collisions', False),
            'off_road': off_road,
        })
        
        # Print progress
        if step % 30 == 0 or step < 10 or off_road:
            print(f"{step:4d} | {x:8.2f} | {y:8.2f} | {v:6.2f} | {theta:6.3f} | "
                  f"{tracking_error:6.3f} | {heading_error:6.3f} | {a_opt:6.3f} | "
                  f"{delta_opt:6.3f} | {steering:6.3f} | {'YES' if off_road else 'NO':>7}")
        
        # Check termination
        done = terminated.get("agent-007", False) or truncated.get("agent-007", False)
        if done:
            print(f"Episode terminated at step {step}")
            break
    
    print("-" * 100)
    env.close()
    
    # Analysis
    print("\n" + "="*100)
    print("PERFORMANCE ANALYSIS".center(100))
    print("="*100)
    
    logs_array = {k: np.array(v) for k, v in logs.items() if k != 'events'}
    
    print(f"\n[TRACKING]")
    print(f"  Mean tracking error: {np.mean(logs_array['tracking_error']):.4f} m")
    print(f"  Max tracking error:  {np.max(logs_array['tracking_error']):.4f} m")
    print(f"  Min tracking error:  {np.min(logs_array['tracking_error']):.4f} m")
    
    print(f"\n[HEADING CONTROL]")
    print(f"  Mean heading error:  {np.mean(np.abs(logs_array['heading_error'])):.4f} rad")
    print(f"  Max heading error:   {np.max(np.abs(logs_array['heading_error'])):.4f} rad")
    print(f"  Steering range:      {np.min(logs_array['steering']):.4f} to {np.max(logs_array['steering']):.4f} rad")
    
    print(f"\n[VELOCITY & ACCELERATION]")
    print(f"  Velocity range:      {np.min(logs_array['velocity'][:, 2]):.2f} to {np.max(logs_array['velocity'][:, 2]):.2f} m/s")
    print(f"  Mean velocity:       {np.mean(logs_array['velocity'][:, 2]):.2f} m/s")
    print(f"  Acceleration range:  {np.min(logs_array['acceleration']):.4f} to {np.max(logs_array['acceleration']):.4f} m/s²")
    
    print(f"\n[OFF-ROAD EVENTS]")
    off_road_count = sum(1 for event in logs['events'] if event['off_road'])
    collision_count = sum(1 for event in logs['events'] if event['collision'])
    print(f"  Off-road steps:      {off_road_count}/{len(logs['steps'])}")
    print(f"  Collision count:     {collision_count}")
    
    if off_road_count > 0:
        off_road_steps = [i for i, event in enumerate(logs['events']) if event['off_road']]
        print(f"  First off-road:      Step {off_road_steps[0]}")
        if off_road_steps:
            step_idx = off_road_steps[0]
            pos = logs['position'][step_idx]
            print(f"    Position: ({pos[0]:.2f}, {pos[1]:.2f})")
            print(f"    Velocity: {logs['velocity'][step_idx][2]:.2f} m/s")
            print(f"    Steering: {logs['steering'][step_idx]:.4f} rad")
            print(f"    Tracking error: {logs['tracking_error'][step_idx]:.4f} m")
    
    # Save logs to file
    log_file = "mpc_performance_log.json"
    # Convert lists to serializable format
    logs_save = {
        'steps': logs['steps'],
        'position': [list(p) for p in logs['position']],
        'heading': [float(h) for h in logs['heading']],
        'ref_position': [list(p) for p in logs['ref_position']],
        'ref_heading': [float(h) for h in logs['ref_heading']],
        'tracking_error': [float(e) for e in logs_array['tracking_error']],
        'heading_error': [float(e) for e in logs_array['heading_error']],
        'acceleration': [float(a) for a in logs_array['acceleration']],
        'steering': [float(s) for s in logs_array['steering']],
        'throttle': logs['throttle'],
        'brake': logs['brake'],
        'steering_action': logs['steering_action'],
        'reward': [float(r) for r in logs_array['reward']],
        'off_road': [bool(o) for o in logs['off_road']],
    }
    
    with open(log_file, 'w') as f:
        json.dump(logs_save, f, indent=2)
    
    print(f"\n[SAVED] Performance logs to {log_file}")
    print("="*100 + "\n")
    
    return logs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Log MPC performance metrics.")
    parser.add_argument("--steps", type=int, default=300, help="Number of steps.")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization.")
    args = parser.parse_args()
    
    logs = run_with_metrics(max_steps=args.steps, headless=not args.visualize)
