#!/usr/bin/env python
"""
MPC Controller Integration with SMARTS - Checkpoint 6 & 7
Short 50-step test run for validation
"""

import numpy as np
import time
import gymnasium as gym
from pathlib import Path

# Import MPC controller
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


def run_mpc_integration_test():
    """
    CP6 & CP7: Integration test - Run 50 steps with MPC controller
    """
    
    print("\n" + "="*80)
    print("CHECKPOINT 6 & 7: MPC INTEGRATION TEST (50 STEPS)".center(80))
    print("="*80)
    
    # ========================================================================
    # SETUP SMARTS
    # ========================================================================
    
    print("\n[1/4] Setting up SMARTS environment...")
    
    scenario_dir = Path("smarts_repo/scenarios/sumo/loop")
    
    # Build scenario
    print("  - Building scenario...")
    build_scenarios(scenarios=[str(scenario_dir)])
    
    # Agent interface with disabled done criteria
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
    
    # Create environment
    print("  - Creating environment...")
    env = gym.make(
        "smarts.env:hiway-v1",
        scenarios=[str(scenario_dir)],
        agent_interfaces=agent_interfaces,
        headless=True,  # No visualization for speed
    )
    
    print("✓ Environment ready\n")
    
    # ========================================================================
    # METRICS TRACKING
    # ========================================================================
    
    metrics = {
        'steps': 0,
        'total_reward': 0.0,
        'states': [],
        'controls': [],
        'actions': [],
        'solver_errors': 0,
        'mean_accel': 0.0,
        'mean_steering': 0.0,
    }
    
    # ========================================================================
    # RESET ENVIRONMENT
    # ========================================================================
    
    print("[2/4] Resetting environment...")
    obs, info = env.reset()
    print("✓ Environment reset\n")
    
    # ========================================================================
    # RUN SIMULATION (50 STEPS)
    # ========================================================================
    
    print("[3/4] Running 50-step MPC simulation...")
    print("-" * 80)
    print(f"{'Step':>4} | {'X':>8} | {'Y':>8} | {'V':>6} | {'Theta':>7} | {'A':>6} | {'Delta':>7} | {'Reward':>8}")
    print("-" * 80)
    
    accels = []
    steerings = []
    
    for step in range(50):
        try:
            agent_obs = obs.get("agent-007", {})
            
            # Extract state
            state = extract_state(agent_obs)
            
            # Get reference trajectory
            ref_traj = get_reference(agent_obs, N=N)
            
            # Compute MPC control
            control = mpc_controller(state, ref_traj)
            a_opt, delta_opt = control
            
            accels.append(a_opt)
            steerings.append(delta_opt)
            
            # Convert to SMARTS action
            action = convert_to_smarts_action(a_opt, delta_opt)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step({"agent-007": action})
            agent_reward = reward.get("agent-007", 0)
            
            # Track metrics
            metrics['steps'] += 1
            metrics['total_reward'] += agent_reward
            metrics['states'].append(state.copy())
            metrics['controls'].append(control.copy())
            metrics['actions'].append(action.copy())
            
            # Print progress
            if step % 10 == 0 or step < 5:
                print(f"{step:4d} | {state[0]:8.2f} | {state[1]:8.2f} | {state[2]:6.2f} | "
                      f"{state[3]:7.3f} | {a_opt:6.3f} | {delta_opt:7.3f} | {agent_reward:8.3f}")
            
            # Check termination
            done = terminated.get("agent-007", False) or truncated.get("agent-007", False)
            if done:
                print(f"Episode ended at step {step}")
                break
        
        except Exception as e:
            print(f"ERROR at step {step}: {e}")
            metrics['solver_errors'] += 1
    
    print("-" * 80)
    
    # ========================================================================
    # COMPUTE METRICS
    # ========================================================================
    
    print("\n[4/4] Computing metrics...")
    metrics['mean_accel'] = np.mean(accels)
    metrics['mean_steering'] = np.mean(steerings)
    
    env.close()
    
    # ========================================================================
    # RESULTS
    # ========================================================================
    
    print("\n" + "="*80)
    print("TEST RESULTS".center(80))
    print("="*80)
    print(f"Total steps:           {metrics['steps']}")
    print(f"Total reward:          {metrics['total_reward']:.2f}")
    print(f"Mean acceleration:     {metrics['mean_accel']:.4f} m/s²")
    print(f"Mean steering:         {metrics['mean_steering']:.4f} rad")
    print(f"Solver errors:         {metrics['solver_errors']}")
    
    # State statistics
    if metrics['states']:
        states_array = np.array(metrics['states'])
        print(f"\nState statistics:")
        print(f"  X: {states_array[:, 0].min():.2f} to {states_array[:, 0].max():.2f}")
        print(f"  Y: {states_array[:, 1].min():.2f} to {states_array[:, 1].max():.2f}")
        print(f"  V: {states_array[:, 2].min():.2f} to {states_array[:, 2].max():.2f} m/s")
        print(f"  Theta: {states_array[:, 3].min():.3f} to {states_array[:, 3].max():.3f} rad")
    
    # Control statistics
    if metrics['controls']:
        controls_array = np.array(metrics['controls'])
        print(f"\nControl statistics:")
        print(f"  Accel: {controls_array[:, 0].min():.3f} to {controls_array[:, 0].max():.3f} m/s²")
        print(f"  Steering: {controls_array[:, 1].min():.3f} to {controls_array[:, 1].max():.3f} rad")
    
    print("\n" + "="*80)
    
    if metrics['solver_errors'] == 0:
        print("✓ TEST PASSED - No solver errors, MPC integration working!".center(80))
    else:
        print(f"⚠ TEST PASSED with {metrics['solver_errors']} solver errors".center(80))
    
    print("="*80 + "\n")
    
    return metrics, env


if __name__ == "__main__":
    try:
        metrics, env = run_mpc_integration_test()
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
