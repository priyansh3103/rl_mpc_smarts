"""
Train a PPO agent for hierarchical tactical driving in SMARTS.

Usage:
    python train.py                         # Train with defaults
    python train.py --timesteps 1000000     # Train longer
    python train.py --headless False        # With visualization (slow)

TensorBoard:
    tensorboard --logdir ./tb_logs/
"""

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from hierarchical_env import HierarchicalDrivingEnv


def make_env(scenario_dir="scenarios/highway_long", headless=True, seed=42):
    """Create and wrap the environment."""
    env = HierarchicalDrivingEnv(scenario_dir=scenario_dir, headless=headless, seed=seed)
    env = Monitor(env)
    return env


def main():
    parser = argparse.ArgumentParser(description="Train PPO for Hierarchical Driving")
    parser.add_argument("--timesteps", type=int, default=500_000,
                        help="Total training timesteps")
    parser.add_argument("--headless", type=str, default="True",
                        help="Run headless (True/False)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--scenario", type=str, default="scenarios/highway_long",
                        help="Path to SMARTS scenario")
    args = parser.parse_args()

    headless = args.headless.lower() != "false"

    print("=" * 60)
    print("HIERARCHICAL RL TRAINING — PPO")
    print("=" * 60)
    print(f"  Timesteps:  {args.timesteps:,}")
    print(f"  Headless:   {headless}")
    print(f"  Seed:       {args.seed}")
    print(f"  LR:         {args.lr}")
    print(f"  Resume:     {args.resume}")
    print("=" * 60)

    # Create environment
    env = make_env(scenario_dir=args.scenario, headless=headless, seed=args.seed)

    # Callbacks
    checkpoint_dir = Path("./checkpoints/")
    checkpoint_dir.mkdir(exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=str(checkpoint_dir),
        name_prefix="ppo_highway",
        verbose=1,
    )

    # Create or load model
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        model = PPO.load(args.resume, env=env)
        # Lower entropy: policy already knows lane-changing.
        # We now need tactical consistency, not random re-exploration.
        model.ent_coef = 0.015
        print(f"  → Entropy coef set to {model.ent_coef} for tactical refinement")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log="./tb_logs/",
            learning_rate=args.lr,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,  # encourage exploration
            seed=args.seed,
            policy_kwargs=dict(
                net_arch=dict(pi=[128, 128], vf=[128, 128]),
            ),
        )

    # Train
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            progress_bar=True,
            tb_log_name="ppo_highway",
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")

    # Save final model
    save_path = "ppo_highway_final"
    model.save(save_path)
    print(f"\nModel saved to: {save_path}")

    env.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
