"""
Model Predictive Control (MPC) for SMARTS Autonomous Vehicle
Using CasADi with kinematic bicycle model
"""

import numpy as np
import casadi as ca
import warnings
warnings.filterwarnings('ignore')

# Import SMARTS heading utilities for proper coordinate handling
try:
    from smarts.core.utils.core_math import radians_to_vec, vec_to_radians
except ImportError:
    # Fallback implementations if SMARTS not immediately available
    def radians_to_vec(h):
        """Convert SMARTS heading to direction vector [x, y]."""
        angle = (h + np.pi * 0.5) % (2 * np.pi)
        return np.array([np.cos(angle), np.sin(angle)])
    
    def vec_to_radians(v):
        """Convert direction vector to SMARTS heading."""
        # Inverse of radians_to_vec
        x, y = v[0], v[1]
        math_angle = np.arctan2(y, x)
        return math_angle - np.pi / 2

# ============================================================================
# VEHICLE MODEL PARAMETERS
# ============================================================================

DT = 0.1                    # Timestep (s)
L = 2.5                     # Wheelbase (m)
N = 12                     # Prediction horizon (steps) - Keep original for tight trajectory tracking
V_REF = 10.0                # Reference velocity (m/s)

# Constraint bounds
A_MIN, A_MAX = -3.0, 3.0    # Acceleration (m/s^2)
DELTA_MIN, DELTA_MAX = -0.5, 0.5  # Steering angle (rad)
V_MIN = 3.0                 # Minimum velocity (m/s) - FIX: Prevent excessive deceleration to near-stall
V_MAX = 12.0                # Maximum velocity (m/s) - Optimized for trajectory tracking stability

# Cost weights - optimized to prevent stalling
# NOTE: These are dynamically modified by tuning script (tune_mpc_weights.py)
W_X = 0.15         # Position X tracking - REDUCED to allow speed recovery
W_Y = 0.15         # Position Y tracking - REDUCED to allow speed recovery
W_THETA = 0.15     # Heading tracking - REDUCED to allow speed recovery
W_V = 0.25         # Velocity tracking - INCREASED from 0.05 to make speed a priority

# Control magnitude weights
W_A = 0.05         # Acceleration magnitude
W_DELTA = 0.25     # Steering angle magnitude

# Control smoothness weights (anti-oscillation)
W_A_SMOOTH = 0.15  # Acceleration smoothness - REDUCED to allow re-acceleration after braking
W_DELTA_SMOOTH = 0.5 # Steering smoothness

# Anti-stalling penalty (dynamically tuned)
W_ANTI_STALL = 0.5  # Penalty for very low speeds (v < 2 m/s) - REDUCED: V_MIN now prevents this

# Reference trajectory
V_REF = 10.0        # Reference velocity

# ============================================================================
# STEP 0: CURVATURE-AWARE SPEED ADAPTATION
# ============================================================================

def compute_curvature(x_ref, y_ref):
    """
    Estimate maximum curvature from reference trajectory using 3-point method.
    
    Args:
        x_ref, y_ref: arrays of waypoint coordinates (length >= 3 preferred)
    
    Returns:
        float: Maximum curvature along trajectory (1/meters)
    """
    curvatures = []
    
    if len(x_ref) < 3:
        return 0.0
    
    for i in range(len(x_ref) - 2):
        x1, y1 = float(x_ref[i]), float(y_ref[i])
        x2, y2 = float(x_ref[i+1]), float(y_ref[i+1])
        x3, y3 = float(x_ref[i+2]), float(y_ref[i+2])
        
        # First segment vector
        dx1, dy1 = x2 - x1, y2 - y1
        # Second segment vector
        dx2, dy2 = x3 - x2, y3 - y2
        
        # Cross product (signed area)
        cross = dx1 * dy2 - dy1 * dx2
        # Dot product
        dot = dx1 * dx2 + dy1 * dy2
        
        # Segment magnitudes
        norm1 = np.sqrt(dx1**2 + dy1**2)
        norm2 = np.sqrt(dx2**2 + dy2**2)
        
        if norm1 * norm2 < 1e-9:
            curvature = 0.0
        else:
            # Turning angle between segments
            angle = np.arctan2(cross, dot)
            # Curvature estimate: angle / average segment length
            curvature = abs(angle) / max(norm1, norm2, 1e-6)
        
        curvatures.append(curvature)
    
    return max(curvatures) if len(curvatures) > 0 else 0.0


def compute_dynamic_speed(x_ref, y_ref):
    """
    Return fixed high reference speed.
    Let V_MAX hard constraint and tracking naturally manage speed.
    Don't explicitly target low speeds (was causing stalling).
    
    Args:
        x_ref, y_ref: Reference trajectory waypoints (not used)
    
    Returns:
        float: Fixed reference speed (m/s)
    """
    # High reference speed - hard V_MAX=12.0 will naturally limit
    # Low W_V weight means speed tracking is soft priority
    return 11.0


# ============================================================================
# STEP 1: EXTRACT STATE FROM SMARTS OBSERVATION
# ============================================================================

def extract_state(agent_obs):
    """
    Extract vehicle state from SMARTS observation.
    
    Args:
        agent_obs: Dictionary from obs["agent-007"]
    
    Returns:
        np.array([x, y, v, theta])
    """
    try:
        ego_state = agent_obs.get('ego_vehicle_state', {})
        
        # Extract position [x, y, z]
        position = ego_state.get('position', [0, 0, 0])
        x = float(position[0])
        y = float(position[1])
        
        # Extract velocity from either 'velocity' or 'linear_velocity'
        # SMARTS uses linear_velocity which is 3D [vx, vy, vz]
        if 'linear_velocity' in ego_state:
            velocity = ego_state.get('linear_velocity', [0, 0, 0])
            vx = float(velocity[0])
            vy = float(velocity[1])
        else:
            # Fallback for other formats
            velocity = ego_state.get('velocity', [0, 0])
            vx = float(velocity[0]) if len(velocity) > 0 else 0
            vy = float(velocity[1]) if len(velocity) > 1 else 0
        
        # Speed is the magnitude
        v = np.sqrt(vx**2 + vy**2)
        # But also check if there's a 'speed' field (faster)
        if 'speed' in ego_state:
            v = float(ego_state['speed'])
        
        # Extract heading
        theta = float(ego_state.get('heading', 0))
        
        state = np.array([x, y, v, theta], dtype=np.float64)
        
        return state
    
    except Exception as e:
        print(f"ERROR extracting state: {e}")
        return np.array([0, 0, 0, 0], dtype=np.float64)


# ============================================================================
# STEP 2: GET REFERENCE TRAJECTORY FROM WAYPOINTS
# ============================================================================

def get_reference(agent_obs, N=50, downsample=3, debug=False):
    """
    Extract reference trajectory from SMARTS waypoints.
    
    Args:
        agent_obs: Dictionary from obs["agent-007"]
        N: Horizon length (number of waypoints needed)
        downsample: Take every Nth waypoint (default 3) to smooth trajectory
    
    Returns:
        Tuple (x_ref, y_ref, theta_ref): each of length N
    """
    global _last_good_reference
    
    try:
        # Try to get waypoint paths
        waypoint_paths = agent_obs.get('waypoint_paths', {})
        
        if not waypoint_paths:
            print("WARNING: No waypoint paths found, using default trajectory")
            # Default: move forward
            x_ref = np.linspace(0, N*0.5, N)
            y_ref = np.zeros(N)
            theta_ref = np.zeros(N)
            v_ref = compute_dynamic_speed(x_ref, y_ref)
            return x_ref, y_ref, theta_ref, v_ref
        
        # Extract position waypoints and lane metadata
        # SMARTS stores waypoints as list of paths (different lanes/routes)
        # Each path is a sequence of [x, y, z] coordinates
        positions_raw = waypoint_paths.get('position', None)
        headings_raw = waypoint_paths.get('heading', None)
        lane_indices_raw = waypoint_paths.get('lane_index', None)  # shape=(num_paths, num_waypoints)
        
        if positions_raw is None or len(positions_raw) == 0:
            print("WARNING: No waypoint positions found, using default trajectory")
            x_ref = np.linspace(0, N*0.5, N)
            y_ref = np.zeros(N)
            theta_ref = np.zeros(N)
            v_ref = compute_dynamic_speed(x_ref, y_ref)
            return x_ref, y_ref, theta_ref, v_ref
        
        # Get ego's current lane_index for lane-matching preference
        ego_pos = agent_obs.get('ego_vehicle_state', {}).get('position', [0,0,0])
        ego_x, ego_y = float(ego_pos[0]), float(ego_pos[1])
        ego_lane_index = agent_obs.get('ego_vehicle_state', {}).get('lane_index', None)
        ego_theta = float(agent_obs.get('ego_vehicle_state', {}).get('heading', 0))
        
        # Extract velocity for sanity checks
        ego_state_dict = agent_obs.get('ego_vehicle_state', {})
        lv = ego_state_dict.get('linear_velocity')
        if lv is None:
            lv = ego_state_dict.get('velocity')
        if lv is None:
            lv = [0.0, 0.0, 0.0]
        lv = np.asarray(lv, dtype=np.float64)
        ego_vx = float(lv[0]) if lv.size > 0 else 0.0
        ego_vy = float(lv[1]) if lv.size > 1 else 0.0
        ego_v_mag = np.sqrt(ego_vx**2 + ego_vy**2)

        # Path selection criteria:
        # 1. Prefer same lane_index as ego (if available)
        # 2. Among same-lane paths, pick closest to ego
        # 3. If no same-lane paths, pick closest overall
        # 4. CRITICAL: reject if dist0 (first waypoint dist) > 10 m (prevents far jumps)
        
        best_path_idx = 0
        best_dist = float('inf')
        best_reversed = False
        best_dist0 = float('inf')  # distance to first waypoint of chosen path
        
        DIST0_THRESHOLD = 12.0  # meters; if ref0 farther than this, prefer other paths
        
        # First pass: find best same-lane path
        same_lane_candidates = []
        for i, path in enumerate(positions_raw):
            path = np.array(path, dtype=np.float64)
            if len(path) < 2:
                continue

            # Compute distance from ego to this path (mean of 5 closest points)
            dists = (path[:, 0] - ego_x)**2 + (path[:, 1] - ego_y)**2
            min_dist = np.mean(np.sort(dists)[:5])
            
            # Get lane_index of this path's first waypoint (if available)
            path_lane_idx = None
            if lane_indices_raw is not None and len(lane_indices_raw) > i:
                lane_idx_path = np.asarray(lane_indices_raw[i], dtype=np.int32)
                if len(lane_idx_path) > 0 and lane_idx_path[0] != -1:  # -1 = no lane
                    path_lane_idx = int(lane_idx_path[0])
            
            # Check if this path matches ego's lane
            if ego_lane_index is not None and path_lane_idx == ego_lane_index:
                same_lane_candidates.append((i, min_dist, path))
        
        # If we found same-lane paths, pick the closest one
        if same_lane_candidates:
            best_path_idx, best_dist, _ = min(same_lane_candidates, key=lambda x: x[1])
        else:
            # Second pass: pick closest path overall
            for i, path in enumerate(positions_raw):
                path = np.array(path, dtype=np.float64)
                if len(path) < 2:
                    continue
                dists = (path[:, 0] - ego_x)**2 + (path[:, 1] - ego_y)**2
                min_dist = np.mean(np.sort(dists)[:5])
                if min_dist < best_dist:
                    best_dist = min_dist
                    best_path_idx = i
        
        # Now determine if this path should be reversed
        path = np.array(positions_raw[best_path_idx], dtype=np.float64)
        if len(path) >= 2:
            # Use SMARTS heading convention: 0=North, π/2=West, π=South, -π/2=East
            # Compare using direction vectors (convention-agnostic)
            
            # Direction vectors at start and end of path
            dx_f = path[1, 0] - path[0, 0]
            dy_f = path[1, 1] - path[0, 1]
            
            dx_b = path[-2, 0] - path[-1, 0]
            dy_b = path[-2, 1] - path[-1, 1]
            
            # Ego facing direction
            ego_vec = radians_to_vec(ego_theta)
            
            # Dot products (closer to 1.0 means more aligned)
            if np.sqrt(dx_f**2 + dy_f**2) > 0.01:
                dot_f = (ego_vec[0] * dx_f + ego_vec[1] * dy_f) / np.sqrt(dx_f**2 + dy_f**2)
            else:
                dot_f = 0
            
            if np.sqrt(dx_b**2 + dy_b**2) > 0.01:
                dot_b = (ego_vec[0] * dx_b + ego_vec[1] * dy_b) / np.sqrt(dx_b**2 + dy_b**2)
            else:
                dot_b = 0
            
            best_reversed = (dot_b > dot_f)



        # Get the raw chosen path and remove zero-padded points (keep full-resolution)
        raw_chosen = np.array(positions_raw[best_path_idx], dtype=np.float64)
        # Filter out rows where both x and y are exactly zero (zero-padding)
        non_zero_mask = ~np.all(raw_chosen[:, :2] == 0.0, axis=1)
        cleaned = raw_chosen[non_zero_mask]

        # Use cleaned path when available, otherwise fall back to raw
        first_path_positions = cleaned if cleaned.size > 0 else raw_chosen.copy()
        
        # CRITICAL: Check dist0 threshold
        # If first waypoint of chosen path is too far from ego, it's likely a bad selection
        if len(first_path_positions) > 0:
            dist0 = np.hypot(first_path_positions[0, 0] - ego_x, first_path_positions[0, 1] - ego_y)
            best_dist0 = dist0
            
            if dist0 > DIST0_THRESHOLD:
                # Path's first waypoint is too far; try other candidate paths
                fallback_idx = None
                fallback_dist0 = dist0
                
                for i, path in enumerate(positions_raw):
                    if i == best_path_idx:
                        continue  # Skip already-selected path
                    path = np.array(path, dtype=np.float64)
                    if len(path) < 2:
                        continue
                    
                    # Clean this path too
                    non_zero_mask_alt = ~np.all(path[:, :2] == 0.0, axis=1)
                    if np.sum(non_zero_mask_alt) == 0:
                        continue
                    cleaned_alt = path[non_zero_mask_alt]
                    
                    # Check dist0 for this alternative
                    if len(cleaned_alt) > 0:
                        dist0_alt = np.hypot(cleaned_alt[0, 0] - ego_x, cleaned_alt[0, 1] - ego_y)
                        if dist0_alt < fallback_dist0 and dist0_alt <= DIST0_THRESHOLD:
                            fallback_idx = i
                            fallback_dist0 = dist0_alt
                
                # If a better fallback found within threshold, use it
                if fallback_idx is not None:
                    best_path_idx = fallback_idx
                    raw_chosen = np.array(positions_raw[best_path_idx], dtype=np.float64)
                    non_zero_mask = ~np.all(raw_chosen[:, :2] == 0.0, axis=1)
                    cleaned = raw_chosen[non_zero_mask]
                    first_path_positions = cleaned if cleaned.size > 0 else raw_chosen.copy()
                    best_dist0 = fallback_dist0
                else:
                    # No good fallback; log warning and use best_good_reference if available
                    if _last_good_reference is not None:
                        x_ref, y_ref, theta_ref, v_ref = _last_good_reference
                        if debug:
                            meta = {'chosen_path_index': -1, 'fallback_used': True, 'reason': f'dist0={dist0:.1f}m > threshold={DIST0_THRESHOLD}m'}
                            return x_ref, y_ref, theta_ref, v_ref, meta
                        return x_ref, y_ref, theta_ref, v_ref
        
        first_path_headings = (
            np.array(headings_raw[best_path_idx], dtype=np.float64)
            if (headings_raw is not None and len(headings_raw) > best_path_idx)
            else None
        )
        if first_path_headings is not None:
            first_path_headings = first_path_headings[non_zero_mask]

        # If the chosen path orientation is backwards relative to the ego heading,
        # reverse the cleaned path so that index 0 is the forward-most waypoint.
        if best_reversed:
            first_path_positions = first_path_positions[::-1].copy()
            if first_path_headings is not None:
                first_path_headings = first_path_headings[::-1].copy()

        # Downsample to reduce curvature and allow vehicle to follow
        # Take every downsample-th waypoint
        downsampled_positions = first_path_positions[::downsample]
        downsampled_headings = first_path_headings[::downsample] if first_path_headings is not None else None
        
        # Extract first N waypoints from downsampled path
        if len(downsampled_positions) >= N:
            positions = downsampled_positions[:N]
            if downsampled_headings is not None:
                headings = downsampled_headings[:N]
            else:
                headings = None
        else:
            # Extend last waypoint if we don't have enough
            positions = downsampled_positions.copy()
            if len(positions) < N:
                last_pos = positions[-1]
                pad_count = N - len(positions)
                pad = np.tile(last_pos, (pad_count, 1))
                positions = np.vstack([positions, pad])
            
            if downsampled_headings is not None:
                headings = downsampled_headings.copy()
                if len(headings) < N:
                    last_heading = headings[-1]
                    pad_headings = np.tile(last_heading, N - len(headings))
                    headings = np.concatenate([headings, pad_headings])
            else:
                headings = None
        
        # Extract x, y from first 2 coordinates (ignore z)
        if positions.ndim == 2 and positions.shape[1] >= 2:
            x_ref = np.array(positions[:, 0], dtype=np.float64)
            y_ref = np.array(positions[:, 1], dtype=np.float64)
        else:
            # Fallback if wrong shape
            x_ref = np.arange(N, dtype=np.float64)
            y_ref = np.zeros(N, dtype=np.float64)
        
        # Compute heading (theta) from consecutive waypoints
        theta_ref = np.zeros(N, dtype=np.float64)
        
        # CRITICAL: Always use provided SMARTS headings if available
        # They are in the correct SMARTS convention (0=North, counter-clockwise)
        if headings is not None and len(headings) >= N:
            theta_ref = np.array(headings[:N], dtype=np.float64)
        else:
            # Fallback: Compute from position differences using SMARTS convention
            # vec_to_radians converts [dx,dy] to SMARTS heading
            for k in range(N - 1):
                dx = x_ref[k+1] - x_ref[k]
                dy = y_ref[k+1] - y_ref[k]
                if abs(dx) > 0.01 or abs(dy) > 0.01:
                    theta_ref[k] = vec_to_radians([dx, dy])
                else:
                    theta_ref[k] = theta_ref[k-1] if k > 0 else 0
            theta_ref[-1] = theta_ref[-2] if N > 1 else 0
        
        # STEP 2.5: Compute dynamic reference speed from curvature
        v_ref = compute_dynamic_speed(x_ref, y_ref)
        
        # Cache this reference as a valid fallback for future frames
        _last_good_reference = (x_ref, y_ref, theta_ref, v_ref)
        
        # Prepare metadata for integration debugging if requested
        meta = {
            'full_paths_count': len(positions_raw) if positions_raw is not None else 0,
            'chosen_path_index': int(best_path_idx),
            'chosen_path_reversed': bool(best_reversed),
            'chosen_path_len': int(len(first_path_positions)),
            'chosen_path_start': tuple(first_path_positions[0].tolist()) if first_path_positions.size else None,
            'chosen_path_end': tuple(first_path_positions[-1].tolist()) if first_path_positions.size else None,
            'dist0': float(best_dist0),
            'dist0_threshold': DIST0_THRESHOLD,
        }

        # Full-resolution cleaned path (for nearest-index calculations)
        x_full = np.array(first_path_positions[:, 0], dtype=np.float64) if first_path_positions.size else np.array([])
        y_full = np.array(first_path_positions[:, 1], dtype=np.float64) if first_path_positions.size else np.array([])

        if debug:
            return x_full, y_full, theta_ref, v_ref, meta

        return x_ref, y_ref, theta_ref, v_ref
    
    except Exception as e:
        print(f"ERROR in get_reference: {e}")
        import traceback
        traceback.print_exc()
        # Return default trajectory
        x_ref = np.linspace(0, N*0.5, N)
        y_ref = np.zeros(N)
        theta_ref = np.zeros(N)
        v_ref = compute_dynamic_speed(x_ref, y_ref)
        return x_ref, y_ref, theta_ref, v_ref


# ============================================================================
# STEP 3: BUILD AND SOLVE MPC PROBLEM
# ============================================================================

# Global solver cache to avoid recompilation
_solver_cache = None
_ref_cache = None
_solver_error_printed = False
_last_good_reference = None  # Fallback reference if current selection is bad


def _sanitize_vector(vec, target_len=None, fill_value=0.0):
    """Convert to finite 1D float vector and optionally force a fixed length."""
    arr = np.array(vec, dtype=np.float64).reshape(-1)
    arr = np.nan_to_num(arr, nan=fill_value, posinf=fill_value, neginf=fill_value)

    if target_len is None:
        return arr

    if arr.size >= target_len:
        return arr[:target_len]

    if arr.size == 0:
        pad_val = fill_value
    else:
        pad_val = arr[-1]

    pad = np.full(target_len - arr.size, pad_val, dtype=np.float64)
    return np.concatenate([arr, pad])

def _build_solver():
    """
    Build the MPC solver once and cache it.
    """
    global _solver_cache
    
    print("[MPC] Building and caching solver...")
    
    # Flatten state and control into vectors
    X_vec = ca.MX.sym('X', 4*(N+1), 1)
    U_vec = ca.MX.sym('U', 2*N, 1)
    
    # Reference trajectory (as symbols, will be plugged in at solve time)
    X_REF = ca.MX.sym('X_ref', N, 1)
    Y_REF = ca.MX.sym('Y_ref', N, 1)
    THETA_REF = ca.MX.sym('THETA_ref', N, 1)
    V_REF_SYM = ca.MX.sym('V_ref', 1, 1)  # Dynamic reference speed
    
    # Initial state (as symbol)
    X0 = ca.MX.sym('X0', 4, 1)
    
    # Build cost and constraints
    cost = 0
    constraints_list = []
    
    # Initial state constraint
    for i in range(4):
        constraints_list.append(X_vec[4*0 + i] - X0[i])
    
    # Dynamics and costs
    for k in range(N):
        x_k = X_vec[4*k]
        y_k = X_vec[4*k + 1]
        v_k = X_vec[4*k + 2]
        theta_k = X_vec[4*k + 3]
        
        a_k = U_vec[2*k]
        delta_k = U_vec[2*k + 1]
        
        # Next state using kinematic bicycle model
        # CRITICAL: theta_k is SMARTS heading (0=North, counter-clockwise)
        # But standard kinematic model uses math angle (0=East, counter-clockwise)
        # Conversion: math_angle = smarts_heading + π/2
        # cos(h + π/2) = -sin(h), sin(h + π/2) = cos(h)
        # 
        # SMARTS coordinates:
        #   x_dot = v * cos(θ + π/2) = -v * sin(θ)
        #   y_dot = v * sin(θ + π/2) = v * cos(θ)
        
        x_next = x_k + v_k * (-ca.sin(theta_k)) * DT
        y_next = y_k + v_k * ca.cos(theta_k) * DT
        v_next = v_k + a_k * DT
        theta_next = theta_k + (v_k / L) * ca.tan(delta_k) * DT
        
        # Constraints
        constraints_list.append(X_vec[4*(k+1)] - x_next)
        constraints_list.append(X_vec[4*(k+1) + 1] - y_next)
        constraints_list.append(X_vec[4*(k+1) + 2] - v_next)
        constraints_list.append(X_vec[4*(k+1) + 3] - theta_next)
        
        # Cost - XY point tracking with symmetric speed control
        dx = x_k - X_REF[k]
        dy = y_k - Y_REF[k]

        # Primary: direct point tracking
        cost = cost + W_X * dx**2
        cost = cost + W_Y * dy**2
        cost = cost + W_THETA * (theta_k - THETA_REF[k])**2
        # Symmetric speed tracking (penalizes both faster AND slower than V_REF)
        cost = cost + W_V * (v_k - V_REF_SYM)**2
        cost = cost + W_A * a_k**2
        cost = cost + W_DELTA * delta_k**2
        
        # ANTI-STALLING: Strongly penalize very low speeds (below 2 m/s)
        # Encourages forward momentum without forcing specific V_REF
        # Weight is dynamically tuned by tuning script
        cost = cost + W_ANTI_STALL * ca.fmax(2.0 - v_k, 0)**2
        
        # NOTE: Removed asymmetric overspeed penalty (was causing v→0 stalling)
        # Hard V_MAX constraint naturally limits peak speeds
        
        if k > 0:
            a_prev = U_vec[2*(k-1)]
            delta_prev = U_vec[2*(k-1) + 1]
            cost = cost + W_A_SMOOTH * (a_k - a_prev)**2
            cost = cost + W_DELTA_SMOOTH * (delta_k - delta_prev)**2
        else:
            cost = cost + W_A_SMOOTH * a_k**2
            cost = cost + W_DELTA_SMOOTH * delta_k**2
    
    # Build NLP
    g = ca.vertcat(*constraints_list)
    x = ca.vertcat(X_vec, U_vec)
    p = ca.vertcat(X0, X_REF, Y_REF, THETA_REF, V_REF_SYM)
    
    nlp = {'f': cost, 'x': x, 'g': g, 'p': p}
    
    # Build bounds
    x_lb = []
    x_ub = []
    
    for k in range(N+1):
        x_lb.extend([-np.inf, -np.inf, V_MIN, -np.inf])
        x_ub.extend([np.inf, np.inf, V_MAX, np.inf])
    
    for k in range(N):
        x_lb.extend([A_MIN, DELTA_MIN])
        x_ub.extend([A_MAX, DELTA_MAX])
    
    g_lb = [0.0] * len(constraints_list)
    g_ub = [0.0] * len(constraints_list)
    
    solver_opts = {
        'ipopt': {
            'max_iter': 100,
            'print_level': 0,
            'acceptable_tol': 1e-3,
        },
        'print_time': 0
    }
    
    solver = ca.nlpsol('solver', 'ipopt', nlp, solver_opts)
    
    _solver_cache = {
        'solver': solver,
        'x_lb': np.array(x_lb),
        'x_ub': np.array(x_ub),
        'g_lb': np.array(g_lb),
        'g_ub': np.array(g_ub),
    }
    
    print("[MPC] Solver cached successfully")
    return _solver_cache


def mpc_controller(state, ref_traj, solver_opts=None):
    """
    Solve MPC problem and return first control action.
    Uses pre-compiled cached solver for efficiency.
    """
    global _solver_cache
    
    if _solver_cache is None:
        _solver_cache = _build_solver()
    
    solver = _solver_cache['solver']
    x_lb = _solver_cache['x_lb']
    x_ub = _solver_cache['x_ub']
    g_lb = _solver_cache['g_lb']
    g_ub = _solver_cache['g_ub']
    
    # Unpack reference trajectory with dynamic speed
    x_ref, y_ref, theta_ref, v_ref = ref_traj


    # Ensure finite numeric vectors with fixed dimensions expected by solver
    state = _sanitize_vector(state, target_len=4, fill_value=0.0)
    x_ref = _sanitize_vector(x_ref, target_len=N, fill_value=state[0])
    y_ref = _sanitize_vector(y_ref, target_len=N, fill_value=state[1])
    theta_ref = _sanitize_vector(theta_ref, target_len=N, fill_value=state[3])
    
    # Ensure v_ref is a finite scalar
    # FIXED: Allow full calibrated range [3.0, 9.5] instead of clamping to 6.0
    # But also respect hard velocity limit V_MAX
    v_ref = float(np.clip(v_ref, 3.0, min(9.5, V_MAX)))
    
    # Build parameters vector: [state (4) + x_ref (N) + y_ref (N) + theta_ref (N) + v_ref (1)]
    parameters = np.concatenate([state, x_ref, y_ref, theta_ref, [v_ref]])
    
    # Initial guess
    x0 = np.zeros(4*(N+1) + 2*N)
    x0[:4] = state
    
    try:
        solution = solver(
            x0=x0,
            p=parameters,
            lbx=x_lb,
            ubx=x_ub,
            lbg=g_lb,
            ubg=g_ub
        )
        
        x_sol = solution['x'].full().flatten()
        u_idx = 4 * (N+1)
        a_opt = x_sol[u_idx]
        delta_opt = x_sol[u_idx + 1]

        # Guard against invalid numerics in solver output
        if not np.isfinite(a_opt):
            a_opt = 0.0
        if not np.isfinite(delta_opt):
            delta_opt = 0.0
        
        return np.array([a_opt, delta_opt], dtype=np.float64)
    
    except Exception as e:
        global _solver_error_printed
        if not _solver_error_printed:
            print("ERROR in solver (full message):")
            print(str(e))
            print(
                f"[DEBUG] state.shape={state.shape}, x_ref.shape={x_ref.shape}, "
                f"y_ref.shape={y_ref.shape}, theta_ref.shape={theta_ref.shape}, "
                f"v_ref={v_ref:.2f}, params.shape={parameters.shape}"
            )
            _solver_error_printed = True
        else:
            print(f"ERROR in solver: {str(e)[:120]}")
        return np.array([0.0, 0.0], dtype=np.float64)


# ============================================================================
# STEP 4: CONVERT TO SMARTS ACTION
# ============================================================================

def convert_to_smarts_action(a, delta):
    """
    Convert MPC control [a, delta] to SMARTS action [throttle, brake, steering].
    
    Args:
        a: Acceleration (m/s^2), range [-3, 3]
        delta: Steering angle (rad), range [-0.5, 0.5]
           NOTE: MPC uses standard textbook convention where positive = LEFT turn
           But SMARTS uses +1 = RIGHT turn. So we must negate!
    
    Returns:
        np.array([throttle, brake, steering])
    
    CRITICAL: SMARTS steering convention is opposite to typical control:
        SMARTS: +1 = RIGHT turn, -1 = LEFT turn
        Textbook MPC: +delta = LEFT turn, -delta = RIGHT turn
        Therefore: always negate delta when sending to SMARTS
    """
    
    # Convert acceleration to throttle/brake
    if a > 0:
        throttle = np.clip(a / 3.0, 0, 1)  # Normalize to [0, 1]
        brake = 0.0
    else:
        throttle = 0.0
        brake = np.clip(-a / 3.0, 0, 1)
    
    # Steering: NEGATE for SMARTS convention (-delta to convert textbook→SMARTS)
    steering = np.clip(-delta, -1.0, 1.0)  # Negate for SMARTS +right convention
    
    action = np.array([throttle, brake, steering], dtype=np.float32)
    
    return action


# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def test_extract_state():
    """Test state extraction with mock observation."""
    print("\n" + "="*70)
    print("CHECKPOINT 2: Testing extract_state()")
    print("="*70)
    
    # Mock observation
    mock_obs = {
        'ego_vehicle_state': {
            'position': [10.0, 20.0],
            'velocity': [3.0, 4.0],
            'heading': 0.5,
        }
    }
    
    state = extract_state(mock_obs)
    print(f"Mock obs: pos=[10, 20], vel=[3, 4], heading=0.5")
    print(f"Extracted state: {state}")
    print(f"Expected: [10.0, 20.0, ~5.0, 0.5]")
    
    assert abs(state[0] - 10.0) < 1e-6, f"x mismatch: {state[0]}"
    assert abs(state[1] - 20.0) < 1e-6, f"y mismatch: {state[1]}"
    assert abs(state[2] - 5.0) < 0.01, f"v mismatch: {state[2]}"
    assert abs(state[3] - 0.5) < 1e-6, f"theta mismatch: {state[3]}"
    
    print("✓ PASSED")


def test_get_reference():
    """Test reference trajectory extraction with mock waypoints."""
    print("\n" + "="*70)
    print("CHECKPOINT 3: Testing get_reference()")
    print("="*70)
    
    # Mock observation with waypoints in correct SMARTS structure
    # waypoint_paths has keys: 'position', 'heading', 'lane_id', 'lane_index', etc.
    mock_obs = {
        'waypoint_paths': {
            'position': np.array([
                [0, 0], [1, 0], [2, 0], [3, 0], [4, 0],
                [5, 0], [6, 0], [7, 0], [8, 0], [9, 0],
            ]),
            'heading': np.array([0]*10),
        }
    }
    
    x_ref, y_ref, theta_ref = get_reference(mock_obs, N=10)
    
    print(f"x_ref: {x_ref}")
    print(f"y_ref: {y_ref}")
    print(f"theta_ref: {theta_ref}")
    print(f"Expected: x = [0..9], y = [0]*10, theta ≈ [0]*10")
    
    assert len(x_ref) == 10, f"x_ref length: {len(x_ref)}"
    assert len(y_ref) == 10, f"y_ref length: {len(y_ref)}"
    assert len(theta_ref) == 10, f"theta_ref length: {len(theta_ref)}"
    assert np.allclose(y_ref, 0), "y_ref should be all zeros"
    assert np.allclose(theta_ref, 0, atol=1e-6), "theta_ref should be near zero"
    
    print("✓ PASSED")


def test_convert_to_smarts_action():
    """Test action conversion."""
    print("\n" + "="*70)
    print("CHECKPOINT 5: Testing convert_to_smarts_action()")
    print("="*70)
    
    # Test positive acceleration
    action = convert_to_smarts_action(a=1.5, delta=0.1)
    print(f"Input: a=1.5, delta=0.1")
    print(f"Output (throttle, brake, steering): {action}")
    assert action[0] > 0 and action[1] == 0, "Positive a should give throttle"
    print("✓ Positive accel test PASSED")
    
    # Test negative acceleration
    action = convert_to_smarts_action(a=-1.5, delta=-0.1)
    print(f"\nInput: a=-1.5, delta=-0.1")
    print(f"Output (throttle, brake, steering): {action}")
    assert action[0] == 0 and action[1] > 0, "Negative a should give brake"
    print("✓ Negative accel test PASSED")
    
    # Test bounds
    action = convert_to_smarts_action(a=10.0, delta=1.0)
    print(f"\nInput: a=10.0 (out of bounds), delta=1.0 (out of bounds)")
    print(f"Output (throttle, brake, steering): {action}")
    assert action[0] <= 1.0, "Throttle should be ≤ 1.0"
    assert action[2] <= 1.0, "Steering should be ≤ 1.0"
    print("✓ Bounds test PASSED")


def test_mpc_solver():
    """Test MPC solver with simple trajectory."""
    print("\n" + "="*70)
    print("CHECKPOINT 4: Testing mpc_controller() solver")
    print("="*70)
    
    # Simple state: at origin, moving at 5 m/s, heading east
    state = np.array([0.0, 0.0, 5.0, 0.0])
    
    # Simple reference: move in straight line
    x_ref = np.linspace(0, 5, N)
    y_ref = np.zeros(N)
    theta_ref = np.zeros(N)
    
    print(f"Initial state: {state}")
    print(f"Reference trajectory: straight line, {N} waypoints")
    
    control = mpc_controller(state, (x_ref, y_ref, theta_ref))
    
    print(f"MPC output control: [a, delta] = {control}")
    print(f"Acceleration: {control[0]:.4f} m/s²")
    print(f"Steering: {control[1]:.4f} rad")
    
    # Sanity checks (with small tolerance for numerical precision)
    assert -3.01 <= control[0] <= 3.01, f"Accel out of bounds: {control[0]}"
    assert -0.51 <= control[1] <= 0.51, f"Steering out of bounds: {control[1]}"
    
    print("✓ PASSED - solver working")


def run_all_tests():
    """Run all checkpoint tests."""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + " MPC CONTROLLER - CHECKPOINT TESTING ".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    
    try:
        print("\nCP1: Checking CasADi installation...")
        print(f"CasADi version: {ca.__version__}")
        print("✓ PASSED - CasADi available\n")
        
        test_extract_state()
        test_get_reference()
        test_convert_to_smarts_action()
        test_mpc_solver()
        
        print("\n" + "#"*70)
        print("# ALL TESTS PASSED ✓".center(70) + "#")
        print("#"*70)
        
        return True
    
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    run_all_tests()
