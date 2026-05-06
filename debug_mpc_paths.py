#!/usr/bin/env python
"""
Debug: Inspect waypoints and reference trajectories that MPC is seeing.
"""

import numpy as np
import gymnasium as gym
from pathlib import Path

from mpc_controller import (
    extract_state,
    get_reference,
    N, DT
)

from smarts.core.agent_interface import AgentInterface, DoneCriteria
from smarts.core.controllers import ActionSpaceType
from smarts.sstudio.scenario_construction import build_scenarios


def debug_mpc_paths():
    """Inspect what path data MPC sees."""
    
    print("\n" + "="*90)
    print("DEBUG: MPC WAYPOINT & REFERENCE TRAJECTORY INSPECTION".center(90))
    print("="*90)
    
    scenario_dir = Path("smarts_repo/scenarios/sumo/loop")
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
        headless=True,
    )
    
    obs, _ = env.reset()
    
    print("\n[STEP 0] At start of episode:")
    agent_obs = obs.get("agent-007", {})
    
    # Check what's in waypoint_paths
    print("\nWaypoint paths structure:")
    wp = agent_obs.get('waypoint_paths', {})
    if wp:
        print(f"  Keys: {list(wp.keys())}")
        positions = wp.get('position', [])
        headings = wp.get('heading', [])
        print(f"  Position count: {len(positions) if hasattr(positions, '__len__') else 'N/A'}")
        print(f"  Heading count: {len(headings) if hasattr(headings, '__len__') else 'N/A'}")
        
        if len(positions) > 0:
            print(f"\n  First 10 waypoints (position):")
            for i, pos in enumerate(positions[:10]):
                print(f"    {i}: {pos}")
    else:
        print("  (empty or not available)")
    
    # Extract state and reference
    state = extract_state(agent_obs)
    x_ref, y_ref, theta_ref = get_reference(agent_obs, N)
    
    print(f"\nExtracted state: [x={state[0]:.2f}, y={state[1]:.2f}, v={state[2]:.2f}, θ={state[3]:.3f}]")
    print(f"\nReference trajectory (N={N} steps, DT={DT}s):")
    print(f"  x_ref: {x_ref}")
    print(f"  y_ref: {y_ref}")
    print(f"  θ_ref: {theta_ref}")
    
    # Compute distances between waypoints
    print(f"\nWaypoint spacing analysis:")
    for k in range(N-1):
        dx = x_ref[k+1] - x_ref[k]
        dy = y_ref[k+1] - y_ref[k]
        dist = np.sqrt(dx**2 + dy**2)
        print(f"  Step {k}→{k+1}: Δx={dx:.2f}, Δy={dy:.2f}, distance={dist:.2f}m")
    
    # Run a few steps and check if path changes
    print("\n" + "-"*90)
    print("Running 10 steps to see if reference trajectory updates...")
    print("-"*90)
    
    for step in range(10):
        action = np.array([0.5, 0.0, 0.1], dtype=np.float32)  # Simple throttle + slight steering
        obs, reward, terminated, truncated, info = env.step({"agent-007": action})
        
        agent_obs = obs.get("agent-007", {})
        state = extract_state(agent_obs)
        x_ref_new, y_ref_new, theta_ref_new = get_reference(agent_obs, N)
        
        print(f"\nStep {step+1}:")
        print(f"  State: x={state[0]:.2f}, y={state[1]:.2f}, v={state[2]:.2f}, θ={state[3]:.3f}")
        print(f"  First 3 ref waypoints: x={x_ref_new[:3]}, y={y_ref_new[:3]}")
        
        # Check if vehicle is on a curve or straight
        if step == 0:
            x_ref = x_ref_new
            y_ref = y_ref_new
        else:
            # See if reference changed significantly
            ref_change = np.linalg.norm(x_ref_new - x_ref) + np.linalg.norm(y_ref_new - y_ref)
            print(f"  Reference change from last: {ref_change:.2f}m")
            x_ref = x_ref_new
            y_ref = y_ref_new
    
    env.close()
    print("\n" + "="*90 + "\n")


if __name__ == "__main__":
    debug_mpc_paths()
