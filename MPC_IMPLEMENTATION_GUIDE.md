# Model Predictive Control (MPC) in SMARTS — Complete Implementation Guide

> Comprehensive guide to building MPC controllers for vehicle trajectory tracking in SMARTS.
> Covers architecture, SMARTS integration challenges, coordinate system handling, common pitfalls, and lessons learned.

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [SMARTS Integration Challenges](#2-smarts-integration-challenges)
3. [Coordinate System Handling (CRITICAL)](#3-coordinate-system-handling--critical)
4. [Kinematic Model in SMARTS](#4-kinematic-model-in-smarts)
5. [Design Choices & Trade-offs](#5-design-choices--trade-offs)
6. [Reference Trajectory Building](#6-reference-trajectory-building)
7. [Path Selection Logic](#7-path-selection-logic)
8. [CasADi Solver Implementation](#8-casadi-solver-implementation)
9. [Steering & Action Conversion](#9-steering--action-conversion)
10. [Validation & Debugging](#10-validation--debugging)
11. [Common Pitfalls & Solutions](#11-common-pitfalls--solutions)
12. [Lessons Learned](#12-lessons-learned)

---

## 1. Overview & Architecture

### Purpose

Model Predictive Control (MPC) is an optimization-based control method that:
- Plans a sequence of optimal control inputs over a finite horizon
- Minimizes deviation from a reference trajectory
- Respects physical constraints (steering limits, acceleration limits)
- Updates the plan at each timestep based on current state

**Why MPC for autonomous vehicles?**
- Handles multi-objective optimization (tracking position, speed, heading)
- Naturally respects constraints without ad-hoc clipping
- Produces smoother, more predictable behavior than reactive controllers

### System Architecture

```
┌─────────────────────────────────────────┐
│  SMARTS Environment                      │
│  ├─ Current ego state (x, y, v, θ)     │
│  └─ Waypoint paths (arrays of x, y, θ) │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│  MPC Controller                          │
│  ├─ Extract ego state                   │
│  ├─ Select reference path               │
│  ├─ Build reference trajectory          │
│  ├─ Solve optimization problem          │
│  └─ Extract first control input         │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│  Action Conversion                       │
│  └─ [a, delta] → [throttle, brake, steer]
└──────────────┬──────────────────────────┘
               │
               ▼
       SMARTS Environment Step
```

### Key Parameters (Configurable)

```python
N = 10                  # horizon steps
DT = 0.1               # timestep [s] — MUST match SMARTS default
L = 2.5                # wheelbase [m]

# Cost weights (tuning parameters)
W_X = 10.0             # position X tracking
W_Y = 10.0             # position Y tracking
W_THETA = 0.5          # heading tracking
W_V = 1.0              # speed tracking (symmetric — penalizes both fast and slow)
W_A = 0.01             # acceleration (smoothness)
W_DELTA = 0.01         # steering rate (smoothness)

# Bounds
V_MIN, V_MAX = 0, 10   # m/s
A_MIN, A_MAX = -3, 3   # m/s^2
DELTA_MIN, DELTA_MAX = -0.5, 0.5  # radians (~±28°)
```

---

## 2. SMARTS Integration Challenges

### The Core Problem

SMARTS uses unusual conventions that differ from standard robotics textbooks:

| Aspect | SMARTS | Textbook/Math | Impact |
|--------|--------|---------------|--------|
| Heading zero | North (+Y) | East (+X) | Offset by π/2 |
| Steering sign | +1 = RIGHT | +1 = LEFT | Must negate output |
| Heading update | Direct use | Requires conversion | Model equations differ |
| Waypoint format | 3D arrays | Variable shapes | Need careful indexing |

### Why This Matters for MPC

MPC is **model-based**. If your kinematic model uses the wrong coordinate convention, the optimizer will produce **systematically wrong predictions**:
- Vehicle turns in opposite direction
- Heading estimates diverge from actual motion
- Path tracking fails after a few steps

This is worse than reactive controllers (like Pure Pursuit) because errors compound over the N-step horizon.

---

## 3. Coordinate System Handling (CRITICAL)

### SMARTS Heading Convention

From `smarts/core/coordinates.py`:
```
"In this space we use radians, 0 is facing north, and turn counter-clockwise."
```

| SMARTS Heading | Direction | Math Angle | `radians_to_vec()` |
|---|---|---|---|
| `0` | North (+Y) | π/2 | `[0, 1]` |
| `π/2` | West (-X) | π | `[-1, 0]` |
| `π` or `-π` | South (-Y) | -π/2 | `[0, -1]` |
| `-π/2` | East (+X) | 0 | `[1, 0]` |

### The Conversion Issue

Standard vehicle kinematic model (textbook):
```
x_dot = v * cos(θ)    # θ is math angle, 0=East
y_dot = v * sin(θ)
```

In SMARTS, `θ` from ego state is **SMARTS heading**, not math angle:
```
math_angle = smarts_heading + π/2
cos(smarts_heading + π/2) = -sin(smarts_heading)
sin(smarts_heading + π/2) = cos(smarts_heading)
```

**Correct kinematic model for SMARTS:**
```
x_dot = v * (-sin(θ_smarts))   # NOT cos!
y_dot = v * cos(θ_smarts)      # NOT sin!
```

### Implementation in MPC

**In the CasADi solver:**
```python
x_next = x_k + v_k * (-ca.sin(theta_k)) * DT
y_next = y_k + v_k * ca.cos(theta_k) * DT
v_next = v_k + a_k * DT
theta_next = theta_k + (v_k / L) * ca.tan(delta_k) * DT
```

**For heading comparisons:**
```python
from smarts.core.utils.core_math import radians_to_vec, vec_to_radians

# Never do this:
alpha = np.arctan2(dy, dx) - ego_heading  # WRONG — mixed conventions!

# Always do this:
heading_vec = radians_to_vec(ego_heading)
alpha = np.arctan2(
    heading_vec[0] * dy - heading_vec[1] * dx,  # cross product
    heading_vec[0] * dx + heading_vec[1] * dy,  # dot product
)

# Or for vectors, use:
vec_heading = vec_to_radians([dx, dy])  # Returns SMARTS heading
```

### Testing Your Model

Create a simple test:
```python
# Vehicle at origin, facing North (heading=0), moving at 1 m/s
x, y, v, theta = 0, 0, 1, 0
dt = 0.1

# Predict next state
x_next = x + v * (-np.sin(theta)) * dt
y_next = y + v * np.cos(theta) * dt

# Expected: y increases, x stays ~0
print(f"Δx={x_next}, Δy={y_next}")  
# Should print: Δx≈0, Δy≈0.1
```

---

## 4. Kinematic Model in SMARTS

### Ackermann Steering Geometry

SMARTS vehicles use Ackermann chassis (standard car model):
- Front wheels turn together at angle `δ` (steering)
- Rear wheels are fixed
- Heading updates based on turning radius

### Full 4-DOF Bicycle Model

| State | Meaning |
|-------|---------|
| `x` | Position X (East-West) |
| `y` | Position Y (North-South) |
| `v` | Speed (scalar, always positive) |
| `θ` | Heading (SMARTS convention) |

**Dynamics equations:**
```
ẋ = v * (-sin θ)          # SMARTS coordinates
ẏ = v * cos θ             # NOT standard textbook!
v̇ = a
θ̇ = (v/L) * tan δ        # Ackermann steering, L=wheelbase
```

**Discrete time (Euler integration):**
```python
x[k+1] = x[k] + v[k] * (-sin(θ[k])) * DT
y[k+1] = y[k] + v[k] * cos(θ[k]) * DT
v[k+1] = v[k] + a[k] * DT
θ[k+1] = θ[k] + (v[k]/L) * tan(δ[k]) * DT
```

### Why Euler Integration?

CasADi supports multiple integration methods (RK4, Collocation) but Euler is:
- Simple and fast
- Sufficient for MPC's short horizon (1.0s at DT=0.1s, N=10 steps)
- Matches SMARTS simulation frequency

For longer horizons (>5s), consider RK4.

### Steering Relationship

The heading rate depends on steering angle:
```
dθ/dt = (v/L) * tan(δ)
```

**Physical interpretation:**
- Larger steering angle → faster heading change
- Higher speed → faster heading change
- Smaller wheelbase → sharper turns

**Constraints:**
```python
DELTA_MAX = 0.5  # radians ≈ ±28° — limited by vehicle physics
V_MAX = 10 m/s
```

---

## 5. Design Choices & Trade-offs

### Choice 1: Optimization Variable Structure

**Option A (chosen)**: Flatten state + control into vectors
```python
X_vec = [x0, y0, v0, θ0, x1, y1, v1, θ1, ..., xN, yN, vN, θN]
U_vec = [a0, δ0, a1, δ1, ..., aN-1, δN-1]
```

**Why?**
- Clean separation: 4*(N+1) state variables, 2*N control variables
- Easy to index: `x[k] = X_vec[4*k]`
- Efficient constraint building via loop

**Alternative**: Dict of arrays (more readable but slower to build)

---

### Choice 2: Open-Loop vs. Receding Horizon

**Implemented: Receding Horizon (standard MPC)**
- Solve full N-step horizon at each timestep
- Execute only first control input `[a0, δ0]`
- Discard trajectory after horizon
- At next step: re-solve with new initial state

**Why?**
- Corrects for model mismatch and disturbances
- Keeps vehicle on track over time
- Proven effective for nonlinear systems

**Cost**: Higher compute (re-solve every dt=0.1s)

---

### Choice 3: Reference Trajectory Source

**Implemented: Waypoint-based with heading extraction**
```python
ref_x = waypoint_x[idx : idx+N]
ref_y = waypoint_y[idx : idx+N]
ref_theta = waypoint_heading[idx : idx+N]  # Try this first
ref_v = constant (user-specified target speed)
```

**Why?**
- Waypoints come from pathfinding (SUMO), already smooth
- Headings are pre-computed (more reliable than computing from waypoint deltas)
- Speed is user-specified (MPC doesn't choose speed, enforces it)

**Alternative**: Compute reference heading from waypoint deltas
```python
ref_theta[k] = np.arctan2(Δy, Δx)  # WRONG — math angle!
# Always convert: vec_to_radians([Δx, Δy])   # CORRECT
```

---

### Choice 4: Speed Reference

**Implemented: Constant reference speed**
```python
V_REF = 5.0  # m/s — fixed target speed
cost += W_V * (v[k] - V_REF)^2  # Symmetric penalty
```

**Why constant?**
- Simplifies controller (one fewer decision variable)
- SMARTS missions don't specify speed profiles
- Works well for highway/suburban driving

**Limitation**: Can't handle traffic jams or stop signs

**Enhancement option**: Pass `V_REF(k)` as parameter (already supported in code)

---

### Choice 5: Cost Weights

**Tuning strategy:**
```python
W_X = W_Y = 10.0      # Primary: track position (highest priority)
W_THETA = 0.5         # Secondary: align heading (lower priority)
W_V = 1.0             # Tertiary: maintain speed
W_A = 0.01            # Auxiliary: smoothness (very low)
W_DELTA = 0.01        # Auxiliary: steering smoothness
```

**Rationale:**
1. Position tracking is critical (safety)
2. Heading alignment prevents arbitrary rotations
3. Speed control maintains other missions (if any)
4. Smoothness improves passenger comfort, stability

**Tuning rule:** If vehicle overshoots path, increase `W_X` and `W_Y`. If jittery, increase `W_A` and `W_DELTA`.

---

## 6. Reference Trajectory Building

### Input

```python
waypoint_paths = {
    'x': np.array([x0, x1, ..., xM]),
    'y': np.array([y0, y1, ..., yM]),
    'heading': np.array([θ0, θ1, ..., θM])
}
current_path_index = 5  # Next waypoint to track
```

### Process

```
1. Extract window of N waypoints starting from current_path_index
2. Pad with last waypoint if fewer than N available
3. Optionally reverse path if heading misaligned (handled by separate logic)
4. Pack into reference trajectory for solver
```

### Code Pattern

```python
# Extract reference trajectory
start_idx = min(current_path_index, len(waypoint_paths['x']) - N)
end_idx = start_idx + N

# Get waypoint window
x_ref = waypoint_paths['x'][start_idx:end_idx]
y_ref = waypoint_paths['y'][start_idx:end_idx]
theta_ref = waypoint_paths['heading'][start_idx:end_idx]

# Pad if needed (at end of path)
if len(x_ref) < N:
    pad_len = N - len(x_ref)
    x_ref = np.concatenate([x_ref, np.full(pad_len, x_ref[-1])])
    y_ref = np.concatenate([y_ref, np.full(pad_len, y_ref[-1])])
    theta_ref = np.concatenate([theta_ref, np.full(pad_len, theta_ref[-1])])

# Sanitize (remove NaNs, clip to reasonable bounds)
x_ref = _sanitize_vector(x_ref, N)
y_ref = _sanitize_vector(y_ref, N)
theta_ref = _sanitize_vector(theta_ref, N)
```

### Critical: Heading Convention

**Problem behavior** (if mixed conventions):
```python
# WRONG:
theta_ref[k] = np.arctan2(y_wpt[k+1] - y_wpt[k], 
                          x_wpt[k+1] - x_wpt[k])
# Result: math angles (0=East) sent to solver expecting SMARTS headings (0=North)
# Vehicle will turn 90° wrong direction
```

**Correct approach:**
```python
# Approach 1: Use pre-computed waypoint headings
theta_ref[k] = waypoint_paths['heading'][start_idx + k]

# Approach 2: Compute from deltas using vec_to_radians
dx = x_wpt[k+1] - x_wpt[k]
dy = y_wpt[k+1] - y_wpt[k]
if np.sqrt(dx**2 + dy**2) > 0.01:
    theta_ref[k] = vec_to_radians([dx, dy])
else:
    theta_ref[k] = ego_heading  # Fallback if degenerate
```

---

## 7. Path Selection Logic

### Problem

SMARTS can provide **multiple paths** from pathfinding:
- Forward path
- Reverse path
- Alternate routes

MPC must select which path to follow.

### Selection Criteria

```python
def select_best_path(ego_x, ego_y, ego_heading, waypoint_paths_list):
    """
    Score each path based on:
    1. Direction alignment (heading)
    2. Proximity to ego vehicle
    3. Forward progress potential
    """
    best_score = -float('inf')
    best_path = None
    
    for path in waypoint_paths_list:
        # Get first waypoint
        x_start, y_start = path['x'][0], path['y'][0]
        dx = x_start - ego_x
        dy = y_start - ego_y
        
        # Compute path direction (SMARTS heading)
        if np.sqrt(dx**2 + dy**2) > 0.01:
            path_heading = vec_to_radians([dx, dy])
        else:
            path_heading = ego_heading  # Degenerate case
        
        # Score components
        heading_alignment = np.cos(normalize_angle(path_heading - ego_heading))
        distance_score = -np.sqrt(dx**2 + dy**2)  # Prefer closer paths
        
        score = heading_alignment * 2.0 + distance_score * 0.01
        
        if score > best_score:
            best_score = score
            best_path = path
    
    return best_path
```

### Why `vec_to_radians()` for Alignment?

**Problem (naive approach):**
```python
path_heading = np.arctan2(dy, dx)  # Returns math angle (0=East)
error = normalize_angle(path_heading - ego_heading)  # WRONG — mixed conventions!
```

**Correct approach:**
```python
path_heading = vec_to_radians([dx, dy])  # Returns SMARTS heading (0=North)
error = normalize_angle(path_heading - ego_heading)  # Both in same convention ✓
```

---

## 8. CasADi Solver Implementation

### Why CasADi?

CasADi is a symbolic optimization framework:
- Build optimization problem symbolically (equations, constraints, objectives)
- Compile into efficient solver code
- Support for nonlinear dynamics (required for vehicle model)

**Alternatives (why not chosen):**
- CVXPY: Convex only, can't handle nonlinear dynamics
- Scipy.optimize: No built-in constraint handling, slower for repeated solves
- Shooting methods: Less robust, require manual Jacobian computation

### Solver Structure

```python
def _build_solver():
    """
    Build optimization problem symbolically.
    Structure:
        Decision variables: [X_vec; U_vec]
        Objective: Σ(tracking costs) + Σ(regularization costs)
        Constraints: dynamics + bounds
    """
    
    # 1. Declare symbolic variables
    X_vec = ca.MX.sym('X', 4*(N+1), 1)      # Full state trajectory
    U_vec = ca.MX.sym('U', 2*N, 1)          # Control trajectory
    X0 = ca.MX.sym('X0', 4, 1)              # Initial state (parameter)
    X_REF = ca.MX.sym('X_ref', N, 1)        # Reference positions (parameters)
    Y_REF = ca.MX.sym('Y_ref', N, 1)
    THETA_REF = ca.MX.sym('THETA_ref', N, 1)
    V_REF = ca.MX.sym('V_ref', 1, 1)        # Reference speed
    
    # 2. Build cost function
    cost = 0
    for k in range(N):
        x_k = X_vec[4*k]
        y_k = X_vec[4*k + 1]
        v_k = X_vec[4*k + 2]
        theta_k = X_vec[4*k + 3]
        
        a_k = U_vec[2*k]
        delta_k = U_vec[2*k + 1]
        
        # Tracking costs
        cost += W_X * (x_k - X_REF[k])**2
        cost += W_Y * (y_k - Y_REF[k])**2
        cost += W_THETA * (theta_k - THETA_REF[k])**2
        cost += W_V * (v_k - V_REF)**2
        
        # Regularization (smoothness)
        cost += W_A * a_k**2
        cost += W_DELTA * delta_k**2
    
    # 3. Build constraints
    constraints = []
    
    # Initial state
    for i in range(4):
        constraints.append(X_vec[i] - X0[i])
    
    # Dynamics
    for k in range(N):
        x_k = X_vec[4*k]
        y_k = X_vec[4*k + 1]
        v_k = X_vec[4*k + 2]
        theta_k = X_vec[4*k + 3]
        
        a_k = U_vec[2*k]
        delta_k = U_vec[2*k + 1]
        
        # CRITICAL: Use SMARTS kinematic model
        x_next = x_k + v_k * (-ca.sin(theta_k)) * DT
        y_next = y_k + v_k * ca.cos(theta_k) * DT
        v_next = v_k + a_k * DT
        theta_next = theta_k + (v_k / L) * ca.tan(delta_k) * DT
        
        # Constraint: X[k+1] must satisfy dynamics from X[k]
        constraints.append(X_vec[4*(k+1)] - x_next)
        constraints.append(X_vec[4*(k+1) + 1] - y_next)
        constraints.append(X_vec[4*(k+1) + 2] - v_next)
        constraints.append(X_vec[4*(k+1) + 3] - theta_next)
    
    # 4. Create optimization problem
    nlp = {
        'x': ca.vertcat(X_vec, U_vec),
        'p': ca.vertcat(X0, X_REF, Y_REF, THETA_REF, V_REF),
        'f': cost,
        'g': ca.vertcat(*constraints)
    }
    
    # 5. Create solver
    options = {
        'ipopt.max_iter': 100,
        'ipopt.print_level': 0,
        'print_time': 0,
    }
    solver = ca.nlpsol('solver', 'ipopt', nlp, options)
    
    return solver
```

### Solving at Timestep

```python
def solve_mpc(current_state, reference_trajectory, reference_speed):
    """
    Solve optimization problem with current state and reference.
    Returns: optimal control input [a, delta]
    """
    
    # Pack initial state
    x0_packed = np.concatenate([current_state, np.zeros(2*N)])
    
    # Pack parameters (reference trajectory)
    params = np.concatenate([
        current_state,
        reference_trajectory['x'],
        reference_trajectory['y'],
        reference_trajectory['theta'],
        [reference_speed]
    ])
    
    # Set bounds
    # State bounds: position unconstrained, speed ∈ [0, V_MAX], heading unconstrained
    lbx = np.concatenate([
        np.full(4*(N+1), -np.inf),  # No state bounds (pure tracking)
        np.tile([A_MIN, DELTA_MIN], N)  # Control bounds
    ])
    ubx = np.concatenate([
        np.full(4*(N+1), np.inf),
        np.tile([A_MAX, DELTA_MAX], N)
    ])
    
    # Dynamics constraints (g = 0)
    lbg = np.zeros(4*N)
    ubg = np.zeros(4*N)
    
    # Solve
    sol = solver(x0=x0_packed, p=params, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    
    # Extract first control input
    u_opt = sol['x'][4*(N+1):(4*(N+1) + 2)]
    a_opt = float(u_opt[0])
    delta_opt = float(u_opt[1])
    
    return a_opt, delta_opt
```

---

## 9. Steering & Action Conversion

### The SMARTS Steering Convention Issue

**SMARTS action space:**
```
action = [throttle, brake, steering]
    throttle ∈ [0, 1]
    brake ∈ [0, 1]
    steering ∈ [-1, 1]
```

**Steering interpretation (from chassis.py):**
```
steering = +1  →  Hard RIGHT turn
steering = -1  →  Hard LEFT turn
steering = 0   →  Straight
```

**Why?** `_apply_steering()` negates the input internally:
```python
target_angle = -steering * max_steering
```

### MPC Output vs. SMARTS Input

**MPC produces:**
- `a`: acceleration in m/s² (textbook convention)
- `delta`: steering angle in radians (textbook convention +delta = left turn)

**SMARTS expects:**
- `throttle, brake`: acceleration actions
- `steering`: [-1, 1] with +1 = RIGHT

### Conversion Function

```python
def convert_to_smarts_action(a, delta):
    """
    Convert MPC output [a, delta] to SMARTS action.
    
    Critical: Handle steering negation for SMARTS convention.
    """
    
    # Acceleration → throttle/brake
    if a > 0:
        throttle = np.clip(a / 3.0, 0, 1)
        brake = 0.0
    else:
        throttle = 0.0
        brake = np.clip(-a / 3.0, 0, 1)
    
    # Steering: NEGATE for SMARTS convention
    # MPC: positive delta → left turn
    # SMARTS: positive steering → right turn
    # Solution: negate delta
    steering = np.clip(-delta, -1.0, 1.0)
    
    action = np.array([throttle, brake, steering], dtype=np.float32)
    return action
```

**Critical check:**
```python
# Test: Command left turn
mpc_delta = 0.2  # Left turn
smarts_steering = -mpc_delta  # = -0.2

# SMARTS interprets -0.2 as LEFT turn ✓
```

---

## 10. Validation & Debugging

### Debug Workflow

**Phase 1: Heading Check**
```python
# Verify kinematic model predicts correct heading changes
ego_heading = 0  # North
ego_x, ego_y = 0, 0
v = 1.0
delta = 0.1  # Small right turn

x_next = ego_x + v * (-np.sin(ego_heading)) * DT
y_next = ego_y + v * np.cos(ego_heading) * DT
theta_next = ego_heading + (v / L) * np.tan(delta) * DT

# Expected: x ~= 0, y ~= 0.1, theta ~= 0.04 (small right turn)
print(f"Position: ({x_next:.3f}, {y_next:.3f}), Heading: {theta_next:.3f}")
```

**Phase 2: Solver Health Check**
```python
# Simple straight-line reference
ref_x = np.linspace(0, 1, N)
ref_y = np.linspace(0, 10, N)
ref_theta = np.zeros(N)  # All facing north

# Solve with ego starting at (0, 0, forward)
a, delta = solve_mpc([0, 0, 1, 0], {'x': ref_x, 'y': ref_y, 'theta': ref_theta}, 1.0)

# Expected: small positive steering (nudge right to track path), low acceleration
print(f"Control: a={a:.3f}, delta={delta:.3f}")
```

**Phase 3: Full Loop Validation**
```python
# Run full simulation for 100 steps
# Log: ego position, reference position, heading error, velocity
# Plot trajectory: ego vs. reference
```

### Common Debug Cases

**Case 1: Vehicle rotates 90°**
Symptom: Vehicle quickly turns wrong direction
Cause: Kinematic model negation error
Fix: Check `x_next = x + v * (-sin(theta))` vs `x_next = x + v * cos(theta)`

**Case 2: Heading error stays large**
Symptom: Vehicle tracks position but ignores heading reference
Cause: `W_THETA` too low or heading convention mismatch
Fix: Increase `W_THETA`, verify reference headings are SMARTS convention

**Case 3: Solver fails to converge**
Symptom: Returns `[0, 0]` control inputs
Cause: Reference trajectory has NaNs or out-of-bounds values
Fix: Sanitize reference trajectory: `_sanitize_vector(ref, N)`

---

## 11. Common Pitfalls & Solutions

### Pitfall 1: Mixing Coordinate Conventions

**❌ WRONG:**
```python
path_heading = np.arctan2(dy, dx)  # math angle
heading_error = path_heading - ego_heading  # mixed conventions!
```

**✓ CORRECT:**
```python
path_heading = vec_to_radians([dx, dy])  # SMARTS heading
heading_error = normalize_angle(path_heading - ego_heading)  # same convention
```

**Why it fails:** Errors accumulate, steering becomes random.

---

### Pitfall 2: Wrong Steering Sign

**❌ WRONG:**
```python
steering = np.clip(delta / 0.5, -1, 1)  # Direct mapping
```

**✓ CORRECT:**
```python
steering = np.clip(-delta / 0.5, -1, 1)  # Negate for SMARTS
```

**Why it fails:** Vehicle turns opposite direction (immediate mission failure).

---

### Pitfall 3: Kinematic Model Uses Standard Equations

**❌ WRONG:**
```python
x_next = x_k + v_k * ca.cos(theta_k) * DT  # Assumes math angle!
y_next = y_k + v_k * ca.sin(theta_k) * DT
```

**✓ CORRECT:**
```python
x_next = x_k + v_k * (-ca.sin(theta_k)) * DT  # SMARTS convention
y_next = y_k + v_k * ca.cos(theta_k) * DT
```

**Why it fails:** MPC predicts wrong trajectory, diverges from actual motion.

---

### Pitfall 4: Reference Trajectory Has NaNs

**❌ WRONG:**
```python
theta_ref = [1.0, nan, 1.5, ...]  # Degenerate waypoint
```

**✓ CORRECT:**
```python
theta_ref = _sanitize_vector(theta_ref, N)  # Fills NaNs with last valid value
```

**Why it fails:** Solver fails, returns `[0, 0]` (vehicle coasts).

---

### Pitfall 5: DT Mismatch

**❌ WRONG:**
```python
DT = 0.05  # But SMARTS timestep is 0.1 by default
```

**✓ CORRECT:**
```python
DT = 0.1  # Match SMARTS default
# Verify: print(env.unwrapped.server_manager.timestep_config.simulation_frequency)
```

**Why it fails:** Predictions don't match actual motion (off by 2x in position).

---

### Pitfall 6: Heading Not Normalized

**❌ WRONG:**
```python
heading_error = path_heading - ego_heading  # Can be outside [-π, π]
```

**✓ CORRECT:**
```python
heading_error = normalize_angle(path_heading - ego_heading)  # Wraps to [-π, π]
```

**Why it fails:** Error appears large when it's actually small (e.g., -3.1 vs. +0.04).

---

## 12. Lessons Learned

### Lesson 1: Model Assumptions Shape Everything

> MPC is **model-based**. If your kinematic model doesn't match SMARTS' coordinate system, you've built a sophisticated system that goes the wrong direction.

**Implication:** Always verify model independently before tuning weights.

---

### Lesson 2: Conventions Are Harder Than Math

> Standard textbooks assume `0 rad = East, CCW positive`. SMARTS assumes `0 rad = North, CCW positive`.
> This offset causes more bugs than any algorithmic issue.

**Implication:** Always use SMARTS utilities (`radians_to_vec`, `vec_to_radians`) instead of raw `cos/sin`.

---

### Lesson 3: Solver Health Tracking Prevents Debugging Hell

> If solver returns `[0, 0]`, it could be:
> - Infeasible problem
> - Bad reference trajectory
> - NaN in parameters
> - IPOPT convergence failure

> Always log: iteration count, cost value, constraint violation, last "good" solution.

**Implication:** Add telemetry from the start of development.

---

### Lesson 4: Receding Horizon Correction Dominates Planning Perfection

> Even with a "perfect" kinematic model, real vehicles have:
> - Tire slip
> - Sensor noise
> - Actuator lag
> - Model mismatch

> Receding horizon (re-solving every step) handles all of this automatically.

**Implication:** Don't over-engineer the model; focus on loop closure.

---

### Lesson 5: Reference Quality Matters More Than Weights

> A poorly selectedreference path (reversals, degenerate points, heading discontinuities)
> defeats any amount of weight tuning.

> Path selection and reference pre-processing should be as robust as the solver.

**Implication:** Spend 50% effort on reference trajectory quality, 50% on optimization.

---

## Appendix: Quick Checklist

Before deploying your MPC:

- ✓ Kinematic model uses `-sin(θ)` for X, `cos(θ)` for Y
- ✓ Reference headings are SMARTS convention (from `vec_to_radians()`)
- ✓ Steering negated when converting to SMARTS action
- ✓ DT matches SMARTS timestep (default 0.1s)
- ✓ Reference trajectory sanitized (no NaNs)
- ✓ Path selection uses heading-aware alignment (not just distance)
- ✓ Solver logging enabled for debugging
- ✓ Weights tuned incrementally (start with `W_X = W_Y = 1`)
- ✓ Tested on simple reference trajectories first
- ✓ Validated heading error stays within ±0.5 rad during tracking

---

## Reference Files

| File | Purpose |
|------|---------|
| `mpc_controller.py` | Main MPC implementation |
| `run_mpc_full_validation.py` | Validation harness and testing |
| `SMARTS_REFERENCE.md` | SMARTS coordinate systems and utilities |
| `pure_pursuit_controller.py` | Simpler baseline (for comparison) |

