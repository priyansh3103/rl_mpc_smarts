import argparse
import time
from stable_baselines3 import PPO
from hierarchical_env import HierarchicalDrivingEnv

def main():
    print("Starting loop scenario evaluation...")
    env = HierarchicalDrivingEnv(
        scenario_dir="smarts_repo/scenarios/sumo/loop", 
        headless=False
    )
    model = PPO.load("ppo_highway_final.zip")
    
    obs, _ = env.reset()
    done = False
    steps = 0
    
    while not done and steps < 500:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        done = terminated or truncated
        steps += 1
        time.sleep(0.1)  # Slow down for visualization
        
    print(f"Finished after {steps} steps.")
    env.close()

if __name__ == "__main__":
    main()
