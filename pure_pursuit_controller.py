import numpy as np
from smarts.core.utils.core_math import radians_to_vec


class PurePursuitController:
    def __init__(
        self,
        wheelbase=2.5,
        min_lookahead=2.5,
        max_lookahead=7.0,
        lookahead_gain=0.25,
    ):
        self.L = wheelbase
        self.min_lookahead = min_lookahead
        self.max_lookahead = max_lookahead
        self.lookahead_gain = lookahead_gain

    def normalize_angle(self, angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def compute_lookahead_distance(self, speed):
        ld = self.min_lookahead + self.lookahead_gain * speed
        return np.clip(ld, self.min_lookahead, self.max_lookahead)

    def find_lookahead_point(
        self,
        ego_x,
        ego_y,
        ego_heading,
        path_x,
        path_y,
        lookahead_distance,
        debug=False,
    ):

        cumulative_dist = 0.0
        valid_points = 0

        for i in range(len(path_x) - 1):

            dx_seg = path_x[i + 1] - path_x[i]
            dy_seg = path_y[i + 1] - path_y[i]

            segment_dist = np.sqrt(
                dx_seg**2 + dy_seg**2
            )

            # ====================================================
            # SKIP DEGENERATE SEGMENTS (too short)
            # ====================================================

            if segment_dist < 0.01:
                if debug:
                    print(f"[SKIP] Segment {i}: degenerate (length={segment_dist:.6f})")
                continue

            valid_points += 1
            cumulative_dist += segment_dist

            target_x = path_x[i + 1]
            target_y = path_y[i + 1]

            dx = target_x - ego_x
            dy = target_y - ego_y

            # ====================================================
            # FORWARD PROJECTION FILTER (using SMARTS heading convention)
            # ====================================================
            
            # SMARTS uses: 0 rad = North, π/2 = West, π = South, 3π/2 = East
            # radians_to_vec converts correctly: heading → (x_component, y_component)
            heading_vec = radians_to_vec(ego_heading)
            
            if debug and i < 2:
                print(f"[DEBUG] heading_raw={ego_heading:.4f} rad, heading_vec={heading_vec}, target=({target_x:.2f},{target_y:.2f}), ego=({ego_x:.2f},{ego_y:.2f}), Δ=({dx:.3f},{dy:.3f})")
            
            forward_proj = (
                dx * heading_vec[0]
                + dy * heading_vec[1]
            )

            if forward_proj <= 0:
                if debug:
                    print(f"[SKIP] Point {i+1}: not forward (proj={forward_proj:.3f})")
                continue

            if cumulative_dist >= lookahead_distance:
                if debug:
                    print(f"[TARGET] Point {i+1}: cumulative_dist={cumulative_dist:.2f} >= lookahead={lookahead_distance:.2f}")
                return target_x, target_y, i + 1

        if debug:
            print(f"[WARNING] Could not find lookahead point. Valid points: {valid_points}, cumulative_dist: {cumulative_dist:.2f} vs lookahead: {lookahead_distance:.2f}")

        return path_x[-1], path_y[-1], len(path_x) - 1

    def compute_steering(
        self,
        ego_x,
        ego_y,
        ego_heading,
        ego_speed,
        path_x,
        path_y,
        debug=False,
    ):
        lookahead_distance = self.compute_lookahead_distance(ego_speed)

        target_x, target_y, target_idx = self.find_lookahead_point(
            ego_x,
            ego_y,
            ego_heading,
            path_x,
            path_y,
            lookahead_distance,
            debug=debug,
        )

        dx = target_x - ego_x
        dy = target_y - ego_y

        # Compute alpha using heading direction vector (avoids convention mismatch)
        # SMARTS heading: 0=North, CCW positive — radians_to_vec handles this correctly
        heading_vec = radians_to_vec(ego_heading)
        # alpha = signed angle FROM heading TO target via atan2(cross, dot)
        alpha = np.arctan2(
            heading_vec[0] * dy - heading_vec[1] * dx,  # cross product (sin)
            heading_vec[0] * dx + heading_vec[1] * dy,  # dot product (cos)
        )

        steering_angle = np.arctan2(
            2 * self.L * np.sin(alpha),
            lookahead_distance,
        )

        # Negate: SMARTS convention is +steering = right turn,
        # but pure pursuit positive alpha (target left) gives positive steering_angle
        steering_normalized = np.clip(-steering_angle / 0.35, -1.0, 1.0)

        debug_dict = {
            "lookahead_distance": lookahead_distance,
            "target_x": target_x,
            "target_y": target_y,
            "target_idx": target_idx,
            "alpha": alpha,
            "steering_angle": steering_angle,
        }

        return steering_normalized, debug_dict