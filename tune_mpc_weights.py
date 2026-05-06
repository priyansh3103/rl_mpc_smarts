#!/usr/bin/env python
"""
Systematic MPC weight tuning script.

Grid searches over cost function weights to find optimal configuration.
Logs real-time progress and final results.
"""

import numpy as np
import time
import gymnasium as gym
from pathlib import Path
import json
import sys
from datetime import datetime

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


# ============================================================================
# TUNING CONFIGURATION
# ============================================================================

# Weight ranges to search
TUNE_GRID = {
    'W_V': [0.15, 0.2, 0.25, 0.3],                     # Velocity - tuning around new baseline 0.25
    'W_DELTA': [0.15, 0.2, 0.25, 0.3],                # Steering - tuning around new baseline
    'ANTI_STALL_PENALTY': [0.1, 0.25, 0.5, 0.75, 1.0],  # Low-speed penalty - reduced from 0.5+ baseline
}

# Fixed weights (not tuned) - UPDATED with new baseline values for continuous operation
FIXED_WEIGHTS = {
    'W_X': 0.15,           # was 0.3 - reduced for speed priority
    'W_Y': 0.15,           # was 0.3 - reduced for speed priority
    'W_THETA': 0.15,       # was 0.2 - reduced for speed priority
    'W_A': 0.05,
    'W_A_SMOOTH': 0.15,    # was 0.5 - reduced for faster re-acceleration
    'W_DELTA_SMOOTH': 0.5,
}

# Test parameters
STEPS_PER_TEST = 350  # Extended from 100 to test longer continuous operation for loop stability
MAX_TESTS = len(TUNE_GRID['W_V']) * len(TUNE_GRID['W_DELTA']) * len(TUNE_GRID['ANTI_STALL_PENALTY'])

# Scoring weights (how much each metric matters)
SCORE_WEIGHTS = {
    'tracking_error': -1.0,          # Lower error better (mild weight)
    'off_road_ratio': -50.0,         # Off-road is BAD (heavy weight)
    'stalling_ratio': -30.0,         # Stalling is BAD (heavy weight)
    'velocity_penalty': -5.0,        # Reward if mean v > 2 m/s
}


# ============================================================================
# TUNING FUNCTIONS
# ============================================================================

def calculate_score(metrics):
    """
    Calculate composite score from metrics.
    Higher score = better configuration.
    """
    tracking_error = metrics['mean_tracking_error']
    off_road_ratio = max(0, metrics['off_road_steps'] / max(1, metrics['steps']))
    stalling_ratio = max(0, metrics['stalling_steps'] / max(1, metrics['steps']))
    mean_velocity = metrics['mean_velocity']
    
    # Composite score
    score = 0.0
    score += SCORE_WEIGHTS['tracking_error'] * tracking_error
    score += SCORE_WEIGHTS['off_road_ratio'] * off_road_ratio
    score += SCORE_WEIGHTS['stalling_ratio'] * stalling_ratio
    
    # Velocity bonus: reward if > 2 m/s, penalize if < 2 m/s
    if mean_velocity >= 2.0:
        score += 10.0  # Bonus for healthy velocity
    else:
        score += SCORE_WEIGHTS['velocity_penalty'] * (2.0 - mean_velocity)
    
    return score


def run_test(w_v, w_delta, anti_stall_penalty, test_num, total_tests):
    """
    Run single MPC test with given weights.
    Returns metrics dict.
    """
    # Monkey-patch the weights into mpc_controller
    import mpc_controller as mc
    mc.W_V = w_v
    mc.W_DELTA = w_delta
    mc.W_ANTI_STALL = anti_stall_penalty
    
    # Reset solver cache to use new weights
    mc._solver_cache = None
    
    print(f"\n[TEST {test_num}/{total_tests}] W_V={w_v:.2f}, W_DELTA={w_delta:.2f}, ANTI_STALL={anti_stall_penalty:.1f}")
    
    try:
        # Reuse already-built scenario (don't rebuild)
        scenario_dir = Path("smarts_repo/scenarios/sumo/loop_no_traffic")
        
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
        
        # Run simulation
        metrics = {
            'steps': 0,
            'tracking_errors': [],
            'velocities': [],
            'steering_angles': [],
            'off_road_steps': 0,
            'stalling_steps': 0,
            'solver_failures': 0,
        }
        
        obs, _ = env.reset()
        
        for step in range(STEPS_PER_TEST):
            try:
                agent_obs = obs.get("agent-007", {})
                state = extract_state(agent_obs)
                ref_traj = get_reference(agent_obs, N=N)
                x_ref, y_ref, theta_ref, v_ref = ref_traj
                
                # Solve MPC
                control = mpc_controller(state, ref_traj)
                a_opt, delta_opt = control
                
                # Convert and step
                action = convert_to_smarts_action(a_opt, delta_opt)
                obs, reward, terminated, truncated, info = env.step({"agent-007": action})
                
                # Track metrics
                metrics['steps'] += 1
                
                # Tracking error (simple XY distance)
                tracking_error = np.linalg.norm(np.array([state[0], state[1]]) - np.array([x_ref[0], y_ref[0]]))
                metrics['tracking_errors'].append(tracking_error)
                
                # Velocity
                metrics['velocities'].append(state[2])
                if state[2] < 1.0:
                    metrics['stalling_steps'] += 1
                
                # Steering saturation
                metrics['steering_angles'].append(delta_opt)
                
                # Off-road check
                events = agent_obs.get('events', {})
                if events.get('off_road'):
                    metrics['off_road_steps'] += 1
                
                # Print progress
                if step % 25 == 0:
                    print(f"    Step {step:3d}: v={state[2]:6.2f} m/s, δ={delta_opt:+6.3f}, err={tracking_error:5.2f}m, stall={metrics['stalling_steps']:3d}")
                
                done = terminated.get("agent-007", False) or truncated.get("agent-007", False)
                if done:
                    print(f"    Episode ended at step {step}")
                    break
                    
            except Exception as e:
                metrics['solver_failures'] += 1
                print(f"    Error at step {step}: {str(e)[:40]}")
                if metrics['solver_failures'] > 5:
                    break
        
        env.close()
        
        # Calculate aggregate metrics
        if metrics['tracking_errors']:
            metrics['mean_tracking_error'] = float(np.mean(metrics['tracking_errors']))
            metrics['max_tracking_error'] = float(np.max(metrics['tracking_errors']))
        else:
            metrics['mean_tracking_error'] = np.inf
            metrics['max_tracking_error'] = np.inf
        
        if metrics['velocities']:
            metrics['mean_velocity'] = float(np.mean(metrics['velocities']))
            metrics['min_velocity'] = float(np.min(metrics['velocities']))
            metrics['max_velocity'] = float(np.max(metrics['velocities']))
        else:
            metrics['mean_velocity'] = 0.0
        
        metrics['off_road_ratio'] = metrics['off_road_steps'] / max(1, metrics['steps'])
        metrics['stalling_ratio'] = metrics['stalling_steps'] / max(1, metrics['steps'])
        
        # Print results
        print(f"  ✓ RESULTS:")
        print(f"    Tracking error:   {metrics['mean_tracking_error']:.3f} m (max {metrics['max_tracking_error']:.3f}m)")
        print(f"    Velocity:         {metrics['mean_velocity']:.2f} m/s (range {metrics['min_velocity']:.2f}-{metrics['max_velocity']:.2f})")
        print(f"    Off-road ratio:   {metrics['off_road_ratio']*100:.1f}% ({metrics['off_road_steps']}/{metrics['steps']} steps)")
        print(f"    Stalling ratio:   {metrics['stalling_ratio']*100:.1f}% ({metrics['stalling_steps']}/{metrics['steps']} steps)")
        print(f"    Solver failures:  {metrics['solver_failures']}")
        
        score = calculate_score(metrics)
        print(f"  SCORE: {score:.2f}")
        
        return metrics, score
        
    except Exception as e:
        print(f"  ✗ TEST FAILED: {str(e)[:60]}")
        return None, -np.inf


def main():
    """Run tuning grid search."""
    
    print("="*80)
    print("MPC WEIGHT TUNING - SYSTEMATIC GRID SEARCH".center(80))
    print("="*80)
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nTuning Configuration:")
    print(f"  W_V (velocity tracking):       {TUNE_GRID['W_V']}")
    print(f"  W_DELTA (steering penalty):    {TUNE_GRID['W_DELTA']}")
    print(f"  ANTI_STALL_PENALTY:            {TUNE_GRID['ANTI_STALL_PENALTY']}")
    print(f"  Total tests: {MAX_TESTS}")
    print(f"  Steps per test: {STEPS_PER_TEST}")
    print(f"\nFixed weights: {FIXED_WEIGHTS}")
    
    # Build scenario once
    print("\n[SETUP] Building scenario (one-time)...")
    scenario_dir = Path("smarts_repo/scenarios/sumo/loop_no_traffic")
    try:
        build_scenarios(scenarios=[str(scenario_dir)])
        print("✓ Scenario ready\n")
    except Exception as e:
        print(f"Note: Scenario build returned error (may be already built): {str(e)[:50]}\n")
    
    print("="*80)
    
    # Results storage
    results = []
    best_score = -np.inf
    best_config = None
    
    test_num = 0
    
    # Grid search
    for w_v in TUNE_GRID['W_V']:
        for w_delta in TUNE_GRID['W_DELTA']:
            for anti_stall in TUNE_GRID['ANTI_STALL_PENALTY']:
                test_num += 1
                
                metrics, score = run_test(w_v, w_delta, anti_stall, test_num, MAX_TESTS)
                
                if metrics is not None:
                    config = {
                        'W_V': w_v,
                        'W_DELTA': w_delta,
                        'ANTI_STALL_PENALTY': anti_stall,
                        'score': score,
                        'metrics': metrics,
                    }
                    results.append(config)
                    
                    if score > best_score:
                        best_score = score
                        best_config = config
                        print(f"  *** NEW BEST SCORE: {score:.2f} ***\n")
    
    # ========================================================================
    # FINAL REPORT
    # ========================================================================
    
    print("\n" + "="*80)
    print("TUNING COMPLETE - FINAL REPORT".center(80))
    print("="*80)
    
    # Sort results by score
    results.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\nTop 5 Configurations:")
    for i, config in enumerate(results[:5], 1):
        w_v = config['W_V']
        w_delta = config['W_DELTA']
        anti_stall = config['ANTI_STALL_PENALTY']
        score = config['score']
        m = config['metrics']
        
        print(f"\n{i}. SCORE {score:.2f}")
        print(f"   W_V={w_v:.2f}, W_DELTA={w_delta:.2f}, ANTI_STALL={anti_stall:.1f}")
        print(f"   Tracking: {m['mean_tracking_error']:.3f}m | Velocity: {m['mean_velocity']:.2f}m/s")
        print(f"   Off-road: {m['off_road_ratio']*100:.1f}% | Stalling: {m['stalling_ratio']*100:.1f}%")
    
    if best_config:
        print(f"\n{'='*80}")
        print(f"BEST CONFIGURATION: SCORE {best_score:.2f}".center(80))
        print(f"{'='*80}")
        print(f"\nWeights:")
        print(f"  W_V = {best_config['W_V']:.2f}")
        print(f"  W_DELTA = {best_config['W_DELTA']:.2f}")
        print(f"  ANTI_STALL_PENALTY = {best_config['ANTI_STALL_PENALTY']:.1f}")
        print(f"\nFixed Weights (keep as-is):")
        for k, v in FIXED_WEIGHTS.items():
            print(f"  {k} = {v}")
        
        print(f"\nMetrics:")
        m = best_config['metrics']
        print(f"  Tracking error:   {m['mean_tracking_error']:.3f} m")
        print(f"  Max error:        {m['max_tracking_error']:.3f} m")
        print(f"  Mean velocity:    {m['mean_velocity']:.2f} m/s")
        print(f"  Velocity range:   {m['min_velocity']:.2f} - {m['max_velocity']:.2f} m/s")
        print(f"  Off-road steps:   {m['off_road_steps']}/{m['steps']} ({m['off_road_ratio']*100:.1f}%)")
        print(f"  Stalling steps:   {m['stalling_steps']}/{m['steps']} ({m['stalling_ratio']*100:.1f}%)")
        print(f"  Solver failures:  {m['solver_failures']}")
        
        print(f"\n{'RECOMMENDATION:'.center(80)}")
        if m['off_road_ratio'] < 0.2:
            print(f"✓ GOOD - Off-road < 20%: Configuration is usable")
        elif m['off_road_ratio'] < 0.5:
            print(f"⚠ MODERATE - Off-road 20-50%: Marginal improvement")
        else:
            print(f"✗ POOR - Off-road > 50%: Needs architectural change (predictive braking/multi-layer)")
        
        if m['stalling_ratio'] < 0.3:
            print(f"✓ GOOD - Stalling < 30%: Vehicle maintains speed")
        else:
            print(f"✗ POOR - Stalling > 30%: Single-layer MPC fundamental limit")
        
        # Save best config
        save_path = Path("best_tuning_config.json")
        with open(save_path, 'w') as f:
            json.dump(best_config, f, indent=2, default=str)
        print(f"\n✓ Best configuration saved to: {save_path}")
    
    # Save all results
    all_results_path = Path("all_tuning_results.json")
    with open(all_results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"✓ All results saved to: {all_results_path}")
    
    print(f"\nEnded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)


if __name__ == "__main__":
    main()
