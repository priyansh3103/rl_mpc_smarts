#!/usr/bin/env python
"""
Simple SMARTS test script - validates installation and runs basic simulation.
"""

import sys

print("=" * 70)
print("SMARTS Installation & Setup Test")
print("=" * 70)

# Test 1: Import SMARTS
print("\n[TEST 1] Checking SMARTS import...")
try:
    import smarts
    print("✓ SMARTS module found")
except ImportError as e:
    print(f"✗ Failed to import SMARTS: {e}")
    sys.exit(1)

# Test 2: Import key components
print("\n[TEST 2] Checking Gymnasium...")
try:
    import gymnasium
    from smarts.env import gymnasium as smarts_gym
    print("✓ Gymnasium imported successfully")
except ImportError as e:
    print(f"✗ Failed to import Gymnasium: {e}")
    sys.exit(1)

# Test 3: List available SMARTS environments
print("\n[TEST 3] Available SMARTS Gymnasium environments...")
try:
    envs = gymnasium.registry.keys()
    smarts_envs = [e for e in envs if 'hiway' in e or 'smarts' in e.lower()]
    if smarts_envs:
        print("✓ Found SMARTS environments:")
        for env_id in smarts_envs:
            print(f"    - {env_id}")
    else:
        print("⚠ No SMARTS environments found (may need to reimport)")
except Exception as e:
    print(f"✗ Error listing environments: {e}")

# Test 4: Test creating a SMARTS environment
print("\n[TEST 4] Creating a SMARTS environment...")
try:
    from smarts.env.gymnasium.hiway_env_v1 import HiWayEnvV1
    from smarts.core.agent_interface import AgentInterface, AgentType
    from smarts.core.controllers import ActionSpaceType
    from smarts.core.scenario import Scenario
    from pathlib import Path
    import smarts
    
    # Get scenario
    smarts_dir = Path(smarts.__file__).parent
    scenario_dir = smarts_dir / "scenarios" / "sumo_scenarios" / "loop"
    
    if not scenario_dir.exists():
        print(f"✗ Scenario not found at {scenario_dir}")
        raise FileNotFoundError(f"Scenario directory not found")
    
    print(f"  Scenario path: {scenario_dir}")
    scenario = Scenario(str(scenario_dir))
    print("✓ Scenario loaded")
    
    # Create agent interface
    agent_interfaces = {
        "agent-007": AgentInterface(
            max_episode_steps=50,
            waypoint_paths=True,
            neighborhood_vehicle_states=True,
            action=ActionSpaceType.TargetPose,
            agenttype=AgentType.Full,
        )
    }
    
    print("  Creating environment...")
    env = HiWayEnvV1(
        scenarios=[scenario],
        agent_interfaces=agent_interfaces,
        headless=True,
        fixed_timestep_sec=0.1,
        seed=42,
    )
    print("✓ Environment created successfully")
    
    # Quick reset test
    print("  Resetting environment...")
    obs, info = env.reset()
    print("✓ Environment reset successful")
    print(f"  Observation type: {type(obs)}")
    
    # Check observation structure
    if isinstance(obs, dict):
        agent_names = list(obs.keys())
        print(f"  Agents in environment: {agent_names}")
        if agent_names:
            agent_name = agent_names[0]
            agent_obs = obs[agent_name]
            if hasattr(agent_obs, 'ego_vehicle_state'):
                ego = agent_obs.ego_vehicle_state
                print(f"✓ Got ego state:")
                print(f"    Position: ({ego.position[0]:.2f}, {ego.position[1]:.2f})")
                print(f"    Speed: {ego.speed:.2f} m/s")
                print(f"    Heading: {ego.heading:.4f} rad")
    
    # Take one step
    print("  Taking one simulation step...")
    actions = {}
    for agent in obs.keys():
        # Get agent's current position for TargetPose action
        agent_obs = obs[agent]
        ego_pos = agent_obs.ego_vehicle_state.position
        ego_heading = agent_obs.ego_vehicle_state.heading
        # Target pose: move forward and keep same heading
        actions[agent] = (ego_pos[0] + 1, ego_pos[1], ego_heading)
    
    obs, reward, terminated, truncated, info = env.step(actions)
    print("✓ Simulation step successful")
    
    env.close()
    print("✓ Environment closed")
        
except Exception as e:
    print(f"✗ Error: {type(e).__name__}")
    print(f"  Message: {str(e)}")
    import traceback
    print("\n  Full traceback:")
    traceback.print_exc()

print("\n" + "=" * 70)
print("Test Summary:")
print("=" * 70)
print("✓ If all tests passed, SMARTS is ready to use!")
print("✓ Run: python run_smarts.py")
print("\nNext steps:")
print("1. Check available SMARTS scenarios in smarts/scenarios/sumo_scenarios/")
print("2. Modify run_smarts.py for your use case")
print("3. Step through environment and collect observations")
print("=" * 70)
