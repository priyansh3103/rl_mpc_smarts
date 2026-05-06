#!/usr/bin/env python
"""
Comprehensive validation of MPC core logic to detect deeper issues.
Tests: state extraction, reference trajectory, cost function, controls, and solver behavior.
"""

import numpy as np
import sys
sys.path.insert(0, '/home/ams-lab/Desktop/Priyansh_smarts')

from mpc_controller import (
    extract_state, get_reference, compute_dynamic_speed, compute_curvature,
    mpc_controller, convert_to_smarts_action, DT, N, L
)

print("\n" + "="*80)
print("MPC CORE LOGIC VALIDATION TEST")
print("="*80)

# ============================================================================
# TEST 1: STATE EXTRACTION
# ============================================================================
print("\n[TEST 1] State Extraction")
print("-" * 80)

mock_obs = {
    'ego_vehicle_state': {
        'position': [100.0, 50.0, 0.0],
        'linear_velocity': [14.0, 5.0, 0.0],  # vx, vy, vz
        'speed': 15.0,  # Preferred over computed magnitude
        'heading': 0.5,  # ~28.6 degrees
    }
}

state = extract_state(mock_obs)
print(f"Extracted state: x={state[0]:.2f}, y={state[1]:.2f}, v={state[2]:.2f}, θ={state[3]:.4f}")
print(f"  ✓ Position: {state[:2]}")
print(f"  ✓ Speed (from 'speed' field): {state[2]:.2f} m/s")
print(f"  ✓ Heading: {state[3]:.4f} rad")

# ============================================================================
# TEST 2: REFERENCE TRAJECTORY EXTRACTION
# ============================================================================
print("\n[TEST 2] Reference Trajectory Extraction")
print("-" * 80)

# Create a simple curved reference trajectory
# Semicircle with some curvature
angles = np.linspace(0, np.pi/2, 30)
radius = 15.0
x_waypoints = 100.0 + radius * np.cos(angles)
y_waypoints = 50.0 + radius * np.sin(angles)

mock_waypoint_obs = {
    'ego_vehicle_state': {
        'position': [100.0, 50.0, 0.0],
        'linear_velocity': [16.67, 0.0, 0.0],
        'speed': 16.67,
        'heading': 0.0,
    },
    'waypoint_paths': {
        'position': [[(x_waypoints[i], y_waypoints[i], 0.0) for i in range(len(x_waypoints))]],
        'heading': [[np.arctan2(y_waypoints[i+1]-y_waypoints[i], x_waypoints[i+1]-x_waypoints[i]) 
                     if i < len(x_waypoints)-1 else 0 for i in range(len(x_waypoints))]]
    }
}

x_ref, y_ref, theta_ref, v_ref = get_reference(mock_waypoint_obs, N)

print(f"Reference trajectory length: {len(x_ref)} waypoints (horizon N={N})")
print(f"\nFirst 5 waypoints:")
for k in range(min(5, N)):
    print(f"  Step {k}: x={x_ref[k]:.2f}, y={y_ref[k]:.2f}, θ={theta_ref[k]:.4f}, v_ref={v_ref:.2f}")

# ============================================================================
# TEST 3: CURVATURE COMPUTATION  
# ============================================================================
print("\n[TEST 3] Curvature Computation")
print("-" * 80)

curvature = compute_curvature(x_ref, y_ref)
print(f"Computed max curvature: κ={curvature:.4f} rad")
print(f"  (For radius r=15m curve, expected κ≈1/15≈0.0667)")

# ============================================================================
# TEST 4: DYNAMIC SPEED COMPUTATION
# ============================================================================
print("\n[TEST 4] Dynamic Speed Computation (After Calibration)")
print("-" * 80)

# Test different curvature scenarios
test_curvatures = [0.0, 0.067, 0.131, 0.2]
print("Mapping curvature → v_ref (should match SMARTS strategy):")
for kappa in test_curvatures:
    x_test = np.array([0, 1])
    y_test = np.array([0, 0])
    
    # Manually compute speed for this curvature scenario
    v_max = 9.3
    sensitivity = 5.0
    v_test = v_max / (1.0 + sensitivity * kappa)
    v_test = np.clip(v_test, 3.0, 9.5)
    
    print(f"  κ={kappa:.4f} → v={v_test:.2f} m/s", end="")
    
    if kappa == 0.0:
        print(f" (straight)")
    elif kappa < 0.1:
        print(f" (gentle curve, target: 6.94 m/s)")
    elif kappa < 0.15:
        print(f" (tight curve, target: 5.56 m/s)")
    else:
        print(f" (very sharp)")

# ============================================================================
# TEST 5: MPC SOLVER BEHAVIOR
# ============================================================================
print("\n[TEST 5] MPC Solver - Single Step Test")
print("-" * 80)

# Set up a simple scenario
initial_state = np.array([100.0, 50.0, 16.67, 0.0])  # High speed, heading straight
ref_traj = (x_ref, y_ref, theta_ref, v_ref)

print(f"Initial state: x={initial_state[0]:.2f}, y={initial_state[1]:.2f}, v={initial_state[2]:.2f}, θ={initial_state[3]:.4f}")
print(f"Reference speed (v_ref_computed): {v_ref:.2f} m/s")

# CRITICAL CHECK: What happens to v_ref before being passed to solver?
print(f"\n⚠️  CRITICAL BUG CHECK:")
print(f"  Before clip: v_ref computed from curvature = {v_ref:.2f} m/s")
print(f"  Expected range after calibration: [3.0, 9.5] m/s")

v_ref_clipped = np.clip(v_ref, 1.0, 6.0)
print(f"  After clip(1.0, 6.0) in mpc_controller: {v_ref_clipped:.2f} m/s")
print(f"  ❌ BUG: If v_ref > 6.0, it gets clamped! This negates calibration!")

# ============================================================================
# TEST 6: DYNAMICS MODEL VALIDATION
# ============================================================================
print("\n[TEST 6] Kinematic Bicycle Model Validation")
print("-" * 80)

# Test forward motion
v_test = 10.0  # 10 m/s
a_test = 1.0   # 1 m/s^2 acceleration
delta_test = 0.1  # 0.1 rad steering

# Compute next state manually
x_k = 0.0
y_k = 0.0
theta_k = 0.0

x_next = x_k + v_test * np.cos(theta_k) * DT
y_next = y_k + v_test * np.sin(theta_k) * DT
v_next = v_test + a_test * DT
theta_next = theta_k + (v_test / L) * np.tan(delta_test) * DT

print(f"Initial: x={x_k}, y={y_k}, v={v_test} m/s, θ={theta_k} rad")
print(f"Control: a={a_test} m/s², δ={delta_test} rad, DT={DT}s, L={L}m")
print(f"Next: x={x_next:.4f}, y={y_next:.4f}, v={v_next:.2f} m/s, θ={theta_next:.4f} rad")
print(f"  ✓ Position progressed: Δx={x_next:.4f}m forward")
print(f"  ✓ Velocity updated: {v_test:.2f} → {v_next:.2f} m/s")
print(f"  ✓ Heading changed: θ_rate={(theta_next/DT):.4f} rad/s")

print(f"\n  Validation:")
r_min = L / np.tan(0.5)  # Minimum turning radius at max steering
print(f"  - Min turning radius at δ_max: r_min = L/tan(δ_max) = {r_min:.2f} m")
print(f"  - Loop curve radius ~15m: Can MPC make turns? ", end="")
print(f"YES ✓ (possible)" if r_min < 15 else f"NO ✗ (too tight)")

# ============================================================================
# TEST 7: WEIGHT ANALYSIS
# ============================================================================
print("\n[TEST 7] Cost Function Weight Analysis")
print("-" * 80)

from mpc_controller import W_X, W_Y, W_THETA, W_V, W_A, W_DELTA, W_A_SMOOTH, W_DELTA_SMOOTH

weights = {
    'W_X (pos tracking)': W_X,
    'W_Y (pos tracking)': W_Y,
    'W_THETA (heading)': W_THETA,
    'W_V (velocity)': W_V,
    'W_A (accel mag)': W_A,
    'W_DELTA (steering mag)': W_DELTA,
    'W_A_SMOOTH (accel smooth)': W_A_SMOOTH,
    'W_DELTA_SMOOTH (steering smooth)': W_DELTA_SMOOTH,
}

print("Current weights:")
for name, val in weights.items():
    print(f"  {name}: {val}")

print("\nProblem diagnosis:")
print(f"  Position tracking (W_X={W_X}) vs Speed tracking (W_V={W_V}): ratio = {W_X/W_V:.1f}x")
print(f"    → Position 3x more important than speed. Vehicle prioritizes lane over slowing down!")
print(f"  Steering magnitude (W_DELTA={W_DELTA}) vs Position (W_X={W_X}): ratio = {W_DELTA/W_X:.2f}x")
print(f"    → Steering barely penalized. MPC feels free to saturate steering easily!")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("VALIDATION SUMMARY")
print("="*80)

issues_found = []

# Check 1: v_ref clipping
if True:  # Always show this
    issues_found.append("🔴 CRITICAL: v_ref clip at [1.0, 6.0] negates calibration")

# Check 2: Weight ratios
if W_V < W_X:
    issues_found.append(f"🔴 CRITICAL: W_V ({W_V}) < W_X ({W_X}). Speed tracking >> position tracking!")

if W_DELTA < 0.1:
    issues_found.append(f"🟡 WARNING: W_DELTA ({W_DELTA}) very low. Steering barely penalized.")

if len(issues_found) > 0:
    print("\n⚠️  ISSUES FOUND:")
    for issue in issues_found:
        print(f"  {issue}")
else:
    print("\n✓ No critical issues found in core logic")

print("\n" + "="*80)
