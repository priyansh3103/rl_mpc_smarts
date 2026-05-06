"""
Evaluate a trained PPO agent for hierarchical driving.

Usage:
    python evaluate.py                                  # Evaluate latest model
    python evaluate.py --model ppo_highway_final        # Specific model
    python evaluate.py --episodes 20 --headless False   # With visualization
"""

import argparse
import numpy as np
from pathlib import Path

from stable_baselines3 import PPO

from hierarchical_env import HierarchicalDrivingEnv
from behavior_planner import ACTION_NAMES


def evaluate(model_path, scenario_dir="scenarios/highway_long", num_episodes=10, headless=False, seed=42):
    """Run evaluation episodes and collect metrics."""
    print("=" * 60)
    print("HIERARCHICAL RL EVALUATION")
    print("=" * 60)
    print(f"  Model:      {model_path}")
    print(f"  Scenario:   {scenario_dir}")
    print(f"  Episodes:   {num_episodes}")
    print(f"  Headless:   {headless}")
    print("=" * 60)

    env = HierarchicalDrivingEnv(scenario_dir=scenario_dir, headless=headless, seed=seed)
    model = PPO.load(model_path)

    # Metrics
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_lane_changes = []
    action_counts = np.zeros(5, dtype=int)

    for ep in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0.0
        steps = 0
        collisions = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            action_counts[action] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

            # Print step info periodically
            if steps % 50 == 0:
                print(
                    f"  Ep {ep+1} | Step {steps:4d} | "
                    f"Action: {ACTION_NAMES[action]:12s} | "
                    f"Reward: {reward:+.3f} | "
                    f"Total: {total_reward:+.1f}"
                )

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_lane_changes.append(env._lane_change_count)

        print(
            f"\n  Episode {ep+1}/{num_episodes}: "
            f"Reward={total_reward:+.1f}, "
            f"Steps={steps}, "
            f"LaneChanges={env._lane_change_count}"
        )

    env.close()

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Episodes:         {num_episodes}")
    print(f"  Avg Reward:       {np.mean(episode_rewards):+.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Avg Length:       {np.mean(episode_lengths):.1f} steps")
    print(f"  Avg Lane Changes: {np.mean(episode_lane_changes):.1f}")
    print(f"\n  Action Distribution:")
    total_actions = action_counts.sum()
    for i, name in enumerate(ACTION_NAMES):
        pct = action_counts[i] / max(total_actions, 1) * 100
        print(f"    {name:15s}: {action_counts[i]:6d} ({pct:5.1f}%)")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained PPO driving agent")
    parser.add_argument("--model", type=str, default="ppo_highway_final",
                        help="Path to saved model (without .zip)")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Number of evaluation episodes")
    parser.add_argument("--headless", type=str, default="False",
                        help="Run headless (True/False)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--scenario", type=str, default="scenarios/highway_long",
                        help="Path to SMARTS scenario")
    args = parser.parse_args()

    headless = args.headless.lower() != "false"
    evaluate(args.model, scenario_dir=args.scenario, num_episodes=args.episodes, headless=headless, seed=args.seed)


if __name__ == "__main__":
    main()
