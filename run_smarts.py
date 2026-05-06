#!/usr/bin/env python
"""
Minimal SMARTS simulation script.

Creates a SMARTS environment with 1 ego vehicle (agent) and optional background traffic.
Steps through the environment and prints observations.
"""

import sys
import time
import numpy as np
from pathlib import Path
import gymnasium as gym

# Import SMARTS classes
from smarts.core.agent_interface import AgentInterface, AgentType, DoneCriteria
from smarts.core.controllers import ActionSpaceType
from smarts.sstudio.scenario_construction import build_scenarios


def create_agent_interfaces():
    """Create agent interface using Loner action type with disabled done criteria.
    
    Loner action type: [throttle, brake, steering]
    Done criteria disabled so simulation runs full duration without early termination.
    """
    return {
        "agent-007": AgentInterface(
            max_episode_steps=1000,
            waypoint_paths=True,  # Show waypoints in visualization
            neighborhood_vehicle_states=True,  # Show other vehicles
            drivable_area_grid_map=False,
            action=ActionSpaceType.Continuous,  # Loner uses continuous actions [throttle, brake, steering]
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


def simple_agent_action(obs_dict):
    """
    Generate a simple action for the agent using Loner action space.
    
    For Loner agent type, action is [throttle, brake, steering]
    bounded in [0, 0, -1] to [1, 1, 1]:
    - throttle: 0.0 to 1.0 (forward acceleration)
    - brake: 0.0 to 1.0 (braking)
    - steering: -1.0 to 1.0 (steering angle)
    """
    if obs_dict is None or not isinstance(obs_dict, dict):
        return None
    
    # Simple constant throttle with gentle steering
    throttle = 0.5     # Medium acceleration
    brake = 0.0        # No braking
    steering = 0.1     # Slight steering to follow the road
    
    return np.array([throttle, brake, steering], dtype=np.float32)


def main():
    """Run a minimal SMARTS simulation."""
    
    print("=" * 70)
    print("SMARTS Minimal Simulation")
    print("=" * 70)
    
    try:
        # Scenario path: use one of SMARTS' built-in scenarios
        import smarts
        
        # Try to find scenarios from the cloned repo first
        local_scenarios = Path("/home/ams-lab/Desktop/Priyansh_smarts/smarts_repo/scenarios/sumo/loop")
        
        if local_scenarios.exists():
            scenario_dir = local_scenarios
            print(f"\n[1] Loading scenario from local clone: {scenario_dir}")
        else:
            # Otherwise try to use installed SMARTS scenarios
            smarts_dir = Path(smarts.__file__).parent
            scenario_dir = smarts_dir / "scenarios" / "sumo_scenarios" / "loop"
            print(f"\n[1] Loading scenario from SMARTS installation: {scenario_dir}")
        
        if not scenario_dir.exists():
            print(f"✗ Scenario not found at {scenario_dir}")
            print("Available scenarios in smarts_repo/scenarios/sumo/:")
            if not local_scenarios.exists():
                smarts_dir = Path(smarts.__file__).parent
            scenarios_path = local_scenarios.parent if local_scenarios.parent.exists() else smarts_dir / "scenarios" / "sumo_scenarios"
            if scenarios_path.exists():
                for s in sorted(scenarios_path.iterdir())[:10]:
                    if s.is_dir():
                        print(f"  - {s.name}")
            return 1
        
        # BUILD SCENARIO - This is required for proper visualization!
        print("\n[2] Building scenario (required for visualization)...")
        build_scenarios(scenarios=[str(scenario_dir)])
        print("✓ Scenario built")
        
        # Create environment using gym.make (follows official SMARTS examples)
        print("\n[3] Creating SMARTS environment...")
        print("     Visualization: ENABLED (headless=False)")
        print("     Note: Envision window at http://localhost:8081")
        print("\n     ⚠️  IMPORTANT: If re-running simulation:")
        print("         - Refresh the browser tab (F5) before this step")
        print("         - Or open a new tab to see fresh visualization")
        print()
        env = gym.make(
            "smarts.env:hiway-v1",
            scenarios=[str(scenario_dir)],
            agent_interfaces=create_agent_interfaces(),
            headless=False,  # Enable visualization
        )
        print("✓ Environment created")
        
        print("\n[4] Resetting environment...")
        obs, info = env.reset()
        print("✓ Environment reset")
        
        print("\n[5] Running simulation for 300 steps...")
        print("-" * 70)
        print("(Visualization live at http://localhost:8081)")
        print("(Slowing down to 0.1s per step for Envision rendering)")
        print()
        
        episode_reward = 0.0
        
        for step in range(300):
            # Get observation for the agent
            if isinstance(obs, dict):
                agent_obs_dict = obs.get("agent-007", None)
            else:
                agent_obs_dict = obs
            
            if agent_obs_dict is None:
                print("No observation received")
                break
            
            # Generate action
            action = simple_agent_action(agent_obs_dict)
            
            if action is None:
                break
            
            # Step the environment
            obs, reward, terminated, truncated, info = env.step({
                "agent-007": action
            })
            
            # Sleep to allow Envision to render the frame
            time.sleep(0.1)
            
            done = terminated.get("agent-007", False) or truncated.get("agent-007", False)
            agent_reward = reward.get("agent-007", 0) if isinstance(reward, dict) else reward
            episode_reward += agent_reward
            
            # Print step information
            if step % 10== 0 or done:  # Print EVERY step (changed from 10)
                if isinstance(obs, dict):
                    agent_obs_dict = obs.get("agent-007", None)
                else:
                    agent_obs_dict = obs
                
                if agent_obs_dict is not None:
                    ego_state = agent_obs_dict.get('ego_vehicle_state', {})
                    position = ego_state.get('position', [0, 0])
                    speed = ego_state.get('speed', 0)
                    heading = ego_state.get('heading', 0)
                    print(
                        f"Step {step:3d} | "
                        f"Pos: ({position[0]:7.2f}, {position[1]:7.2f}) | "
                        f"Speed: {speed:6.2f} m/s | "
                        f"Heading: {heading:6.2f} rad | "
                        f"Reward: {agent_reward:7.3f}"
                    )
            
            if done:
                print(f"\nEpisode ended at step {step}")
                break
        
        print("-" * 70)
        print(f"\nFinal Statistics:")
        print(f"  Episode reward: {episode_reward:.2f}")
        print(f"  Total steps: {step + 1}")
        
        # Close environment
        env.close()
        print("\n✓ Environment closed successfully")
        print("=" * 70)
        print("✓ Simulation completed successfully!")
        print("=" * 70)
        return 0
        
    except Exception as e:
        print(f"\n✗ Error during simulation: {type(e).__name__}")
        print(f"Message: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
