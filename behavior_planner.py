"""
Behavior Planner — Converts RL discrete actions into waypoint path + target speed.

The planner maps high-level tactical decisions to low-level controller targets:
  - Lane changes → select the waypoint path whose lane_index matches target lane
  - Speed changes → adjust target speed for the PID controller

The planner does NOT generate trajectories. It relies on SMARTS-provided
waypoint paths which already include paths for adjacent lanes.
"""

import numpy as np

# ── Action Constants ────────────────────────────────────────────
KEEP_LANE = 0
CHANGE_LEFT = 1
CHANGE_RIGHT = 2
SLOW_DOWN = 3
SPEED_UP = 4

ACTION_NAMES = ["KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT", "SLOW_DOWN", "SPEED_UP"]


class BehaviorPlanner:
    def __init__(
        self,
        cruise_speed=10.0,
        speed_delta=2.0,
        min_speed=2.0,
        max_speed=13.5,
        num_lanes=3,
        lane_change_cooldown_steps=20,  # 2 seconds at 10 Hz
    ):
        self.cruise_speed = cruise_speed
        self.target_speed = cruise_speed
        self.speed_delta = speed_delta
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.num_lanes = num_lanes
        self.lane_change_cooldown_steps = lane_change_cooldown_steps

        self.target_lane = 0
        self._cooldown_counter = 0
        self._last_action = KEEP_LANE

    def reset(self, initial_lane=0):
        """Reset planner state at episode start."""
        self.target_lane = initial_lane
        self.target_speed = self.cruise_speed
        self._cooldown_counter = 0
        self._last_action = KEEP_LANE

    def plan(self, action, ego_lane_index, waypoint_paths_raw):
        """
        Convert RL action into target path and speed.

        Args:
            action: int in {0,1,2,3,4}
            ego_lane_index: current lane index from ego_vehicle_state
            waypoint_paths_raw: dict from SMARTS observation with keys
                "position", "lane_index", etc.

        Returns:
            path_x: np.ndarray of x coordinates (or None if no path found)
            path_y: np.ndarray of y coordinates (or None if no path found)
            target_speed: float target speed for PID
            action_taken: the actual action executed (may differ if cooldown active)
        """
        # Decrement cooldown
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1

        # Process action
        action_taken = action
        if action == CHANGE_LEFT:
            if self._cooldown_counter <= 0 and self.target_lane < self.num_lanes - 1:
                self.target_lane += 1
                self._cooldown_counter = self.lane_change_cooldown_steps
            else:
                action_taken = KEEP_LANE  # cooldown or boundary → keep lane

        elif action == CHANGE_RIGHT:
            if self._cooldown_counter <= 0 and self.target_lane > 0:
                self.target_lane -= 1
                self._cooldown_counter = self.lane_change_cooldown_steps
            else:
                action_taken = KEEP_LANE

        elif action == SPEED_UP:
            self.target_speed = min(
                self.target_speed + self.speed_delta, self.max_speed
            )

        elif action == SLOW_DOWN:
            self.target_speed = max(
                self.target_speed - self.speed_delta, self.min_speed
            )
        # KEEP_LANE: no changes

        self._last_action = action_taken

        # Select waypoint path matching target lane
        path_x, path_y = self._select_path_by_lane(
            waypoint_paths_raw, self.target_lane, ego_lane_index
        )

        return path_x, path_y, self.target_speed, action_taken

    def _select_path_by_lane(self, waypoint_paths_raw, target_lane, ego_lane_index):
        """
        Select the waypoint path whose lane_index matches target_lane.

        Falls back to ego's current lane if target lane path not found,
        then to any non-empty path as last resort.
        """
        positions_raw = waypoint_paths_raw.get("position", None)
        lane_indices_raw = waypoint_paths_raw.get("lane_index", None)

        if positions_raw is None or lane_indices_raw is None:
            return None, None

        best_path = None
        fallback_path = None  # ego's current lane
        any_path = None  # last resort

        for i in range(len(positions_raw)):
            path = np.asarray(positions_raw[i], dtype=np.float64)

            if len(path) < 3:
                continue

            # Remove zero-padded waypoints
            non_zero = ~np.all(path[:, :2] == 0.0, axis=1)
            path = path[non_zero]

            if len(path) < 3:
                continue

            path_x = path[:, 0]
            path_y = path[:, 1]

            # Get this path's lane index (from first valid waypoint)
            lane_idx_array = np.asarray(lane_indices_raw[i], dtype=np.int32)
            lane_idx_array = lane_idx_array[non_zero[:len(lane_idx_array)]]

            if len(lane_idx_array) == 0:
                continue

            path_lane = int(lane_idx_array[0])

            if any_path is None:
                any_path = (path_x, path_y)

            if path_lane == ego_lane_index and fallback_path is None:
                fallback_path = (path_x, path_y)

            if path_lane == target_lane:
                best_path = (path_x, path_y)
                break  # found target lane

        if best_path is not None:
            return best_path
        elif fallback_path is not None:
            # Target lane path not available — stay in current lane
            self.target_lane = ego_lane_index
            return fallback_path
        elif any_path is not None:
            return any_path
        else:
            return None, None

    @property
    def last_action_name(self):
        return ACTION_NAMES[self._last_action]
