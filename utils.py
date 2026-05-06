import numpy as np


N_PATH_POINTS = 80


def normalize_angle(angle):
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def calculate_lateral_error(ego_x, ego_y, ego_heading, path_x, path_y):
    """
    Calculate lateral (cross-track) error - perpendicular distance from ego to path.
    Positive = left of path, Negative = right of path
    """
    if len(path_x) < 2:
        return 0.0, 0.0, 0.0
    
    # Find closest point on path
    dists = np.sqrt((path_x - ego_x)**2 + (path_y - ego_y)**2)
    closest_idx = np.argmin(dists)
    
    # Get two points to define line segment
    if closest_idx < len(path_x) - 1:
        p1_x, p1_y = path_x[closest_idx], path_y[closest_idx]
        p2_x, p2_y = path_x[closest_idx + 1], path_y[closest_idx + 1]
    else:
        p1_x, p1_y = path_x[closest_idx - 1], path_y[closest_idx - 1]
        p2_x, p2_y = path_x[closest_idx], path_y[closest_idx]
    
    # Vector from p1 to p2
    seg_dx = p2_x - p1_x
    seg_dy = p2_y - p1_y
    seg_len = np.sqrt(seg_dx**2 + seg_dy**2)
    
    if seg_len < 0.001:
        return 0.0, 0.0, 0.0
    
    # Vector from p1 to ego
    ego_dx = ego_x - p1_x
    ego_dy = ego_y - p1_y
    
    # Cross product for signed lateral error
    cross = ego_dx * seg_dy - ego_dy * seg_dx
    lateral_error = cross / seg_len
    
    # Path heading at this segment
    path_heading = np.arctan2(seg_dy, seg_dx)
    
    return lateral_error, path_heading, closest_idx


def extract_ego_state(agent_obs):
    ego_state = agent_obs.get("ego_vehicle_state", {})

    position = ego_state.get("position", [0, 0, 0])

    x = float(position[0])
    y = float(position[1])

    speed = float(ego_state.get("speed", 0.0))
    heading = float(ego_state.get("heading", 0.0))

    return {
        "x": x,
        "y": y,
        "speed": speed,
        "heading": heading,
    }

def select_best_path(agent_obs, n_forward_points=80, debug=False):

    waypoint_paths = agent_obs.get("waypoint_paths", {})

    positions_raw = waypoint_paths.get("position", None)
    lane_indices_raw = waypoint_paths.get("lane_index", None)

    if positions_raw is None or len(positions_raw) == 0:
        return None, None, None, None

    ego_state = agent_obs.get("ego_vehicle_state", {})

    ego_pos = ego_state.get("position", [0, 0, 0])

    ego_x = float(ego_pos[0])
    ego_y = float(ego_pos[1])

    ego_heading = float(ego_state.get("heading", 0.0))
    ego_lane_index = ego_state.get("lane_index", None)

    DIST0_THRESHOLD = 12.0

    best_path_idx = None
    best_score = float("inf")

    same_lane_candidates = []

    # ============================================================
    # SEARCH ALL CANDIDATE PATHS
    # ============================================================

    for i, path in enumerate(positions_raw):

        path = np.array(path, dtype=np.float64)

        if len(path) < 3:
            continue

        path_raw_len = len(path)

        # --------------------------------------------------------
        # REMOVE ZERO PADDING
        # --------------------------------------------------------

        non_zero_mask = ~np.all(path[:, :2] == 0.0, axis=1)
        path = path[non_zero_mask]
        
        path_clean_len = len(path)

        if len(path) < 3:
            continue

        path_x = path[:, 0]
        path_y = path[:, 1]

        # --------------------------------------------------------
        # DISTANCE TO EGO
        # --------------------------------------------------------

        dists = np.sqrt(
            (path_x - ego_x) ** 2 +
            (path_y - ego_y) ** 2
        )

        closest_idx = np.argmin(dists)

        min_dist = dists[closest_idx]

        if debug:
            print(
                f"[PATH {i} ANALYSIS] "
                f"Raw: {path_raw_len} pts → Clean: {path_clean_len} pts | "
                f"Closest idx: {closest_idx}/{path_clean_len-1} | "
                f"Dist: {min_dist:.2f}m"
            )

        # --------------------------------------------------------
        # LOCAL PATH HEADING
        # --------------------------------------------------------

        if closest_idx < len(path) - 1:

            dx = (
                path[closest_idx + 1, 0]
                - path[closest_idx, 0]
            )

            dy = (
                path[closest_idx + 1, 1]
                - path[closest_idx, 1]
            )

        else:

            dx = (
                path[closest_idx, 0]
                - path[closest_idx - 1, 0]
            )

            dy = (
                path[closest_idx, 1]
                - path[closest_idx - 1, 1]
            )

        # Convert math angle (0=East) to SMARTS heading (0=North) by subtracting π/2
        path_heading = np.arctan2(dy, dx) - np.pi / 2

        heading_error = abs(
            normalize_angle(path_heading - ego_heading)
        )

        # --------------------------------------------------------
        # LANE INDEX
        # --------------------------------------------------------

        path_lane_idx = None

        if (
            lane_indices_raw is not None
            and len(lane_indices_raw) > i
        ):

            lane_idx_path = np.asarray(
                lane_indices_raw[i],
                dtype=np.int32,
            )

            if (
                len(lane_idx_path) > 0
                and lane_idx_path[0] != -1
            ):
                path_lane_idx = int(lane_idx_path[0])

        # --------------------------------------------------------
        # SCORE
        # --------------------------------------------------------

        score = (
            1.0 * min_dist
            + 4.0 * heading_error
        )

        if debug:
            print(
                f"[PATH {i}] "
                f"lane={path_lane_idx} | "
                f"dist={min_dist:.2f} | "
                f"heading_err={heading_error:.2f} | "
                f"score={score:.2f}"
            )

        candidate = (
            i,
            score,
            path,
        )

        # --------------------------------------------------------
        # SAME-LANE PRIORITY
        # --------------------------------------------------------

        if (
            ego_lane_index is not None
            and path_lane_idx == ego_lane_index
        ):

            same_lane_candidates.append(candidate)

        elif score < best_score:

            best_path_idx = i
            best_score = score

    # ============================================================
    # PRIORITIZE SAME-LANE PATHS
    # ============================================================

    if same_lane_candidates:

        best_candidate = min(
            same_lane_candidates,
            key=lambda x: x[1]
        )

        best_path_idx = best_candidate[0]

    if best_path_idx is None:
        return None, None, None, None

    # ============================================================
    # FINAL CLEANED PATH
    # ============================================================

    path = np.array(
        positions_raw[best_path_idx],
        dtype=np.float64,
    )

    non_zero_mask = ~np.all(path[:, :2] == 0.0, axis=1)

    path = path[non_zero_mask]

    if len(path) < 3:
        return None, None, None, None

    # ============================================================
    # FINAL REVERSE CHECK
    # ============================================================

    path_x = path[:, 0]
    path_y = path[:, 1]

    dists = np.sqrt(
        (path_x - ego_x) ** 2 +
        (path_y - ego_y) ** 2
    )

    closest_idx = np.argmin(dists)

    if closest_idx < len(path) - 1:

        dx = (
            path[closest_idx + 1, 0]
            - path[closest_idx, 0]
        )

        dy = (
            path[closest_idx + 1, 1]
            - path[closest_idx, 1]
        )

    else:

        dx = (
            path[closest_idx, 0]
            - path[closest_idx - 1, 0]
        )

        dy = (
            path[closest_idx, 1]
            - path[closest_idx - 1, 1]
        )

    # Convert math angle (0=East) to SMARTS heading (0=North) by subtracting π/2
    path_heading = np.arctan2(dy, dx) - np.pi / 2

    heading_error = abs(
        normalize_angle(path_heading - ego_heading)
    )

    # ============================================================
    # FIND EGO POSITION IN PATH (closest to ego's actual position)
    # ============================================================
    
    dists = np.sqrt(
        (path_x - ego_x) ** 2 +
        (path_y - ego_y) ** 2
    )

    closest_idx = np.argmin(dists)
    dist0 = dists[closest_idx]

    if debug:
        print(
            f"[SELECT] closest={closest_idx}, dist={dist0:.3f}m, "
            f"path_len={len(path_x)}"
        )

    # ============================================================
    # SANITY CHECK: Ensure enough forward points exist
    # ============================================================

    if dist0 > DIST0_THRESHOLD:

        if debug:
            print(
                f"[WARNING] Bad path selection: {dist0:.2f} m away"
            )

        return None, None, None, None
    
    # ============================================================
    # FORWARD SLICE - Take points AFTER closest_idx onward
    # ============================================================

    forward_x = path_x[closest_idx:]
    forward_y = path_y[closest_idx:]
    
    if debug:
        print(
            f"[SLICE] closest={closest_idx}/{len(path_x)-1}, "
            f"using {len(forward_x)} forward pts"
        )

    # ============================================================
    # REJECT ONLY IF NO FORWARD POINTS EXIST
    # ============================================================

    if len(forward_x) < 1:

        if debug:
            print(
                f"[WARNING] "
                f"No forward points"
            )

        return None, None, None, None

    # ============================================================
    # VALIDATE PATH NOT COMPLETELY DEGENERATE (frozen repeated points)
    # ============================================================

    if len(forward_x) > 1:
        segment_lengths = np.sqrt(
            np.diff(forward_x)**2 + np.diff(forward_y)**2
        )

        mean_segment_length = np.mean(segment_lengths)
        
        # Use very strict threshold - only reject if points are literally identical
        if mean_segment_length < 0.0001:
            if debug:
                print(
                    f"[WARNING] "
                    f"Path frozen (mean segment={mean_segment_length:.9f})"
                )
            return None, None, None, None

    # ============================================================
    # OK - USE AVAILABLE REAL POINTS (NO PADDING)
    # ============================================================

    return (
        forward_x,
        forward_y,
        best_path_idx,
        closest_idx,
    )