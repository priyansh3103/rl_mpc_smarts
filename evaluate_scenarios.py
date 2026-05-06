#!/usr/bin/env python
"""
Multi-Scenario Policy Evaluation
Evaluates trained PPO policy on different SMARTS scenarios: loop, intersections, figure_eight, etc.
"""

import argparse
import time
import json
from pathlib import Path
from stable_baselines3 import PPO
from hierarchical_env import HierarchicalDrivingEnv

# Available scenarios in smarts_repo/scenarios/sumo/
AVAILABLE_SCENARIOS = [
    "loop",
    "loop_no_traffic",
    "figure_eight",
    "intersections/2lane",
    "intersections/2lane_circle",
    "intersections/4lane",
    "intersections/4lane_t",
    "intersections/6lane",
    "merge",
    "cloverleaf",
    "minicity",
    "straight",
    "vehicle_following",
    "zoo_intersection",
]

def evaluate_scenario(scenario_name, model_path, num_episodes=3, max_steps=500, headless=True, verbose=True):
    """
    Evaluate policy on a specific scenario.
    
    Args:
        scenario_name: Name of scenario (e.g., "loop", "intersections", "figure_eight")
        model_path: Path to trained PPO model (.zip file)
        num_episodes: Number of episodes to run
        max_steps: Max steps per episode
        headless: Whether to run headless (no visualization)
        verbose: Print progress
    
    Returns:
        dict with metrics: avg_episode_length, total_reward, success_count, etc.
    """
    
    scenario_path = f"smarts_repo/scenarios/sumo/{scenario_name}"
    
    if verbose:
        print("\n" + "="*80)
        print(f"SCENARIO: {scenario_name.upper()}".center(80))
        print("="*80)
        print(f"Model: {model_path}")
        print(f"Episodes: {num_episodes}, Max steps: {max_steps}")
        print(f"Headless: {headless}\n")
    
    # Load model
    try:
        model = PPO.load(model_path)
        if verbose:
            print(f"✓ Model loaded: {model_path}")
    except FileNotFoundError:
        print(f"✗ Model not found: {model_path}")
        return None
    
    # Create environment
    try:
        env = HierarchicalDrivingEnv(
            scenario_dir=scenario_path,
            headless=headless,
            max_episode_steps=max_steps,
        )
        if verbose:
            print(f"✓ Environment created: {scenario_name}\n")
    except Exception as e:
        print(f"✗ Failed to create environment for {scenario_name}: {e}")
        return None
    
    # Metrics
    metrics = {
        "scenario": scenario_name,
        "episodes": num_episodes,
        "total_steps": 0,
        "total_reward": 0.0,
        "episode_lengths": [],
        "episode_rewards": [],
        "completion_rate": 0.0,
    }
    
    # Run episodes
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        episode_reward = 0.0
        
        if verbose:
            print(f"Episode {ep+1}/{num_episodes}...", end=" ", flush=True)
        
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            done = terminated or truncated
            steps += 1
        
        metrics["total_steps"] += steps
        metrics["total_reward"] += episode_reward
        metrics["episode_lengths"].append(steps)
        metrics["episode_rewards"].append(episode_reward)
        
        if verbose:
            status = "✓ COMPLETED" if steps == max_steps else "○ ENDED"
            print(f"{status} | Steps: {steps}, Reward: {episode_reward:.2f}")
        
        # Slow visualization if not headless
        if not headless:
            time.sleep(0.5)
    
    env.close()
    
    # Compute summary statistics
    if num_episodes > 0:
        metrics["avg_episode_length"] = metrics["total_steps"] / num_episodes
        metrics["avg_episode_reward"] = metrics["total_reward"] / num_episodes
        completed = sum(1 for l in metrics["episode_lengths"] if l == max_steps)
        metrics["completion_rate"] = completed / num_episodes
    
    if verbose:
        print(f"\nSummary:")
        print(f"  Avg. Episode Length: {metrics['avg_episode_length']:.1f} steps")
        print(f"  Avg. Episode Reward: {metrics['avg_episode_reward']:.2f}")
        print(f"  Completion Rate: {metrics['completion_rate']*100:.1f}%")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained policy on different SMARTS scenarios"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ppo_highway_final.zip",
        help="Path to trained PPO model",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=["loop", "intersections/2lane", "figure_eight"],
        help=f"Scenarios to evaluate (default: loop intersections/2lane figure_eight). Available: {', '.join(AVAILABLE_SCENARIOS)}",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="Number of episodes per scenario",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Max steps per episode",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without visualization (faster)",
    )
    parser.add_argument(
        "--save-results",
        type=str,
        default=None,
        help="Path to save results as JSON",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List available scenarios and exit",
    )
    
    args = parser.parse_args()
    
    # List available scenarios
    if args.list_scenarios:
        print("\nAvailable SMARTS scenarios:")
        for i, scenario in enumerate(AVAILABLE_SCENARIOS, 1):
            print(f"  {i}. {scenario}")
        return
    
    # Validate model exists
    if not Path(args.model).exists():
        print(f"ERROR: Model file not found: {args.model}")
        return
    
    # Validate scenarios
    invalid_scenarios = set(args.scenarios) - set(AVAILABLE_SCENARIOS)
    if invalid_scenarios:
        print(f"WARNING: Unknown scenarios: {invalid_scenarios}")
        print(f"Available: {', '.join(AVAILABLE_SCENARIOS)}")
        args.scenarios = [s for s in args.scenarios if s in AVAILABLE_SCENARIOS]
    
    if not args.scenarios:
        print("ERROR: No valid scenarios to evaluate")
        return
    
    # Run evaluation
    all_results = []
    
    for scenario in args.scenarios:
        result = evaluate_scenario(
            scenario,
            args.model,
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            headless=args.headless,
            verbose=True,
        )
        if result:
            all_results.append(result)
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY".center(80))
    print("="*80)
    for result in all_results:
        print(f"\n{result['scenario'].upper()}:")
        print(f"  Avg Length: {result['avg_episode_length']:.1f} steps")
        print(f"  Avg Reward: {result['avg_episode_reward']:.2f}")
        print(f"  Completion: {result['completion_rate']*100:.1f}%")
    
    # Save results if requested
    if args.save_results:
        with open(args.save_results, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n✓ Results saved to {args.save_results}")


if __name__ == "__main__":
    main()
