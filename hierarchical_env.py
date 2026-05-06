"""
HierarchicalDrivingEnv — Gymnasium wrapper for hierarchical RL in SMARTS.

Architecture:
    RL Policy (Discrete actions)
        → BehaviorPlanner (action → path + target speed)
        → PurePursuit + PID (path + speed → throttle/brake/steering)
        → SMARTS vehicle (Continuous action)

The RL agent never directly outputs steering/throttle. It makes tactical
decisions (lane keep, lane change, speed up, slow down) which the behavior
planner translates to waypoint paths and target speeds for the classical
controllers.
"""

import logging
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from smarts.core.agent_interface import (
    AgentInterface,
    DoneCriteria,
    NeighborhoodVehicles,
    Waypoints,
)
from smarts.core.controllers import ActionSpaceType
from smarts.core.utils.core_math import radians_to_vec
from smarts.sstudio.scenario_construction import build_scenarios

from behavior_planner import (
    BehaviorPlanner,
    KEEP_LANE,
    CHANGE_LEFT,
    CHANGE_RIGHT,
    SLOW_DOWN,
    SPEED_UP,
)
from pure_pursuit_controller import PurePursuitController
from pid_controller import PIDSpeedController

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)

AGENT_ID = "agent-007"

# ── Environment Constants ──────────────────────────────────────
NUM_LANES = 3
SPEED_LIMIT = 13.89  # m/s ≈ 50 km/h
LANE_WIDTH = 3.2  # meters (from SUMO net)
MAX_DETECT_DIST = 50.0  # max distance for neighbor detection
ACTION_REPEAT = 5  # RL decides every 5 SMARTS steps (2 Hz)


class HierarchicalDrivingEnv(gym.Env):
    """
    Hierarchical driving environment.

    Observation: 12-dimensional normalized vector
    Action: Discrete(5) — keep_lane, change_left, change_right, slow_down, speed_up
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        scenario_dir=None,
        headless=True,
        max_episode_steps=1000,
        action_repeat=ACTION_REPEAT,
        seed=42,
    ):
        super().__init__()

        if scenario_dir is None:
            scenario_dir = str(
                Path(__file__).parent / "scenarios" / "highway_3lane"
            )

        self._scenario_dir = scenario_dir
        self._headless = headless
        self._max_episode_steps = max_episode_steps
        self._action_repeat = action_repeat
        self._seed = seed

        # ── Spaces ─────────────────────────────────────────────
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(12,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(5)

        # ── Controllers ───────────────────────────────────────
        self._pp_controller = PurePursuitController(
            wheelbase=2.5,
            min_lookahead=2.0,
            max_lookahead=6.0,
            lookahead_gain=0.18,
        )
        self._pid_controller = PIDSpeedController(
            kp=0.4, ki=0.02, kd=0.05,
        )
        self._planner = BehaviorPlanner(
            cruise_speed=10.0,
            speed_delta=2.0,
            min_speed=2.0,
            max_speed=SPEED_LIMIT,
            num_lanes=NUM_LANES,
            lane_change_cooldown_steps=20,
        )

        # ── Internal state ─────────────────────────────────────
        self._smarts_env = None
        self._step_count = 0
        self._prev_ego_pos = None
        self._last_lane = 0
        self._lane_change_count = 0
        self._total_reward = 0.0
        # Outcome-based reward state
        self._was_blocked = False
        self._prev_front_dist = MAX_DETECT_DIST
        self._prev_speed = 0.0
        self._blocked_lane = None
        self._prev_rl_action = KEEP_LANE

    def _make_smarts_env(self):
        """Create the underlying SMARTS environment."""
        build_scenarios(scenarios=[self._scenario_dir])

        agent_interfaces = {
            AGENT_ID: AgentInterface(
                max_episode_steps=self._max_episode_steps,
                waypoint_paths=Waypoints(lookahead=60),
                neighborhood_vehicle_states=NeighborhoodVehicles(radius=MAX_DETECT_DIST),
                action=ActionSpaceType.Continuous,
                done_criteria=DoneCriteria(
                    collision=True,
                    off_road=True,
                    off_route=False,
                    on_shoulder=False,
                    wrong_way=False,
                    not_moving=False,
                ),
            )
        }

        env = gym.make(
            "smarts.env:hiway-v1",
            scenarios=[self._scenario_dir],
            agent_interfaces=agent_interfaces,
            headless=self._headless,
            seed=self._seed,
        )
        return env

    def reset(self, seed=None, options=None):
        """Reset the environment."""
        if seed is not None:
            self._seed = seed

        # Create or recreate SMARTS env
        if self._smarts_env is not None:
            try:
                self._smarts_env.close()
            except Exception:
                pass

        self._smarts_env = self._make_smarts_env()
        obs, info = self._smarts_env.reset()

        # Reset internal state
        self._step_count = 0
        self._pid_controller.reset()
        self._prev_ego_pos = None
        self._lane_change_count = 0
        self._total_reward = 0.0
        self._was_blocked = False
        self._prev_front_dist = MAX_DETECT_DIST
        self._prev_speed = 0.0
        self._blocked_lane = None
        self._prev_rl_action = KEEP_LANE

        # Extract ego state to initialize planner
        agent_obs = obs.get(AGENT_ID, {})
        ego_state = agent_obs.get("ego_vehicle_state", {})
        ego_lane = int(ego_state.get("lane_index", 0))
        self._last_lane = ego_lane
        self._planner.reset(initial_lane=ego_lane)

        # Build initial observation
        rl_obs = self._extract_observation(agent_obs)
        return rl_obs, info

    def step(self, rl_action):
        """
        Execute one RL step (with action repeat).

        The RL action is held constant for `action_repeat` SMARTS steps,
        while the low-level controllers run at full rate.
        """
        # ── SIMPLE ACTION MASKING ──
        # Prevent impossible lane changes and apply a mild penalty
        invalid_action_penalty = 0.0
        agent_obs = self._last_agent_obs
        ego_state = agent_obs.get("ego_vehicle_state", {})
        ego_lane = int(ego_state.get("lane_index", 0))

        if rl_action == CHANGE_LEFT and ego_lane == NUM_LANES - 1:
            rl_action = KEEP_LANE
            invalid_action_penalty = -0.1
        elif rl_action == CHANGE_RIGHT and ego_lane == 0:
            rl_action = KEEP_LANE
            invalid_action_penalty = -0.1

        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for repeat_step in range(self._action_repeat):
            agent_obs, step_reward, terminated, truncated, info = (
                self._execute_one_smarts_step(rl_action)
            )
            total_reward += step_reward

            if terminated or truncated:
                break

        total_reward += invalid_action_penalty
        rl_obs = self._extract_observation(agent_obs)
        self._total_reward += total_reward

        return rl_obs, total_reward, terminated, truncated, info

    def _execute_one_smarts_step(self, rl_action):
        """Execute a single SMARTS step using the hierarchical pipeline."""
        self._step_count += 1

        # Get current SMARTS observation
        # (we need to use the last observation from env — stored via step)
        # On first call, we rely on the reset observation

        # 1. Extract ego state
        agent_obs = self._last_agent_obs
        ego_state = agent_obs.get("ego_vehicle_state", {})
        ego_x = float(ego_state.get("position", [0, 0, 0])[0])
        ego_y = float(ego_state.get("position", [0, 0, 0])[1])
        ego_speed = float(ego_state.get("speed", 0.0))
        ego_heading = float(ego_state.get("heading", 0.0))
        ego_lane = int(ego_state.get("lane_index", 0))

        waypoint_paths = agent_obs.get("waypoint_paths", {})

        # 2. Behavior planner: RL action → path + target speed
        path_x, path_y, target_speed, action_taken = self._planner.plan(
            rl_action, ego_lane, waypoint_paths
        )

        # 3. Compute control actions
        if path_x is not None and len(path_x) >= 3:
            steering, _ = self._pp_controller.compute_steering(
                ego_x, ego_y, ego_heading, ego_speed, path_x, path_y
            )
            throttle, brake, _ = self._pid_controller.compute(
                target_speed, ego_speed
            )
        else:
            # No valid path — brake
            steering = 0.0
            throttle = 0.0
            brake = 0.5

        # 4. Send continuous action to SMARTS
        smarts_action = {
            AGENT_ID: np.array(
                [float(throttle), float(brake), float(steering)],
                dtype=np.float32,
            )
        }

        obs, reward, terminated_dict, truncated_dict, info = (
            self._smarts_env.step(smarts_action)
        )

        agent_obs = obs.get(AGENT_ID, {})
        self._last_agent_obs = agent_obs

        # Resolve termination (SMARTS returns dicts)
        terminated = terminated_dict.get(AGENT_ID, False)
        truncated = truncated_dict.get(AGENT_ID, False)
        if "__all__" in terminated_dict:
            terminated = terminated or terminated_dict["__all__"]
        if "__all__" in truncated_dict:
            truncated = truncated or truncated_dict["__all__"]

        # Track lane changes
        current_lane = int(
            agent_obs.get("ego_vehicle_state", {}).get("lane_index", ego_lane)
        )
        if current_lane != self._last_lane:
            self._lane_change_count += 1
            self._last_lane = current_lane

        # Compute RL reward
        step_reward = self._compute_reward(
            agent_obs, rl_action, ego_speed, terminated
        )

        return agent_obs, step_reward, terminated, truncated, info

    def _extract_observation(self, agent_obs):
        """
        Extract 12-dimensional normalized observation vector.

        [0]  ego_speed            — normalized by speed_limit
        [1]  ego_lane_index       — normalized by (num_lanes - 1)
        [2]  heading_error        — normalized by π
        [3]  lateral_error        — normalized by lane_width
        [4]  front_dist           — normalized by max_detect_dist
        [5]  front_rel_speed      — normalized by speed_limit
        [6]  left_lane_free       — binary
        [7]  right_lane_free      — binary
        [8]  left_lane_exists     — binary
        [9]  right_lane_exists    — binary
        [10] rear_dist            — normalized by max_detect_dist
        [11] speed_limit_ratio    — ego_speed / speed_limit
        """
        ego_state = agent_obs.get("ego_vehicle_state", {})
        ego_pos = np.array(ego_state.get("position", [0, 0, 0]), dtype=np.float64)
        ego_speed = float(ego_state.get("speed", 0.0))
        ego_heading = float(ego_state.get("heading", 0.0))
        ego_lane = int(ego_state.get("lane_index", 0))

        # Store for next step
        self._last_agent_obs = agent_obs
        self._prev_ego_pos = ego_pos[:2].copy()

        # ── Heading error from closest waypoint ────────────────
        heading_error = 0.0
        lateral_error = 0.0
        waypoint_paths = agent_obs.get("waypoint_paths", {})
        wp_positions = waypoint_paths.get("position", None)
        wp_headings = waypoint_paths.get("heading", None)

        if wp_positions is not None and wp_headings is not None:
            heading_error, lateral_error = self._compute_path_errors(
                ego_pos, ego_heading, ego_lane, wp_positions, wp_headings,
                waypoint_paths.get("lane_index", None),
            )

        # ── Neighbor vehicle analysis ──────────────────────────
        front_dist, front_rel_speed, rear_dist, left_free, right_free = (
            self._analyze_neighbors(agent_obs, ego_pos, ego_speed, ego_heading, ego_lane)
        )

        # ── Build observation vector ───────────────────────────
        obs = np.array([
            np.clip(ego_speed / SPEED_LIMIT, 0.0, 1.0),                  # [0]
            ego_lane / max(NUM_LANES - 1, 1),                             # [1]
            np.clip(heading_error / np.pi, -1.0, 1.0),                    # [2]
            np.clip(lateral_error / LANE_WIDTH, -1.0, 1.0),               # [3]
            np.clip(front_dist / MAX_DETECT_DIST, 0.0, 1.0),             # [4]
            np.clip(front_rel_speed / SPEED_LIMIT, -1.0, 1.0),           # [5]
            float(left_free),                                              # [6]
            float(right_free),                                             # [7]
            float(ego_lane < NUM_LANES - 1),                              # [8] left exists
            float(ego_lane > 0),                                           # [9] right exists
            np.clip(rear_dist / MAX_DETECT_DIST, 0.0, 1.0),              # [10]
            np.clip(ego_speed / SPEED_LIMIT, 0.0, 1.0),                  # [11]
        ], dtype=np.float32)

        return obs

    def _compute_path_errors(
        self, ego_pos, ego_heading, ego_lane, wp_positions, wp_headings, wp_lane_indices
    ):
        """Compute heading error and lateral error from closest same-lane waypoint."""
        heading_error = 0.0
        lateral_error = 0.0
        min_dist = float("inf")

        for i in range(len(wp_positions)):
            path = np.asarray(wp_positions[i], dtype=np.float64)

            # Check lane index
            if wp_lane_indices is not None:
                lane_arr = np.asarray(wp_lane_indices[i], dtype=np.int32)
                if len(lane_arr) > 0 and int(lane_arr[0]) != ego_lane:
                    continue

            # Filter zero-padding
            non_zero = ~np.all(path[:, :2] == 0.0, axis=1)
            path = path[non_zero]

            if len(path) < 2:
                continue

            # Find closest waypoint
            dists = np.linalg.norm(path[:, :2] - ego_pos[:2], axis=1)
            closest_idx = np.argmin(dists)

            if dists[closest_idx] < min_dist:
                min_dist = dists[closest_idx]

                # Heading error
                headings_clean = np.asarray(wp_headings[i], dtype=np.float32)
                headings_clean = headings_clean[non_zero[:len(headings_clean)]]

                if closest_idx < len(headings_clean):
                    wp_h = float(headings_clean[closest_idx])
                    heading_error = self._normalize_angle(wp_h - ego_heading)

                # Lateral error (cross-track)
                if closest_idx < len(path) - 1:
                    seg_dx = path[closest_idx + 1, 0] - path[closest_idx, 0]
                    seg_dy = path[closest_idx + 1, 1] - path[closest_idx, 1]
                elif closest_idx > 0:
                    seg_dx = path[closest_idx, 0] - path[closest_idx - 1, 0]
                    seg_dy = path[closest_idx, 1] - path[closest_idx - 1, 1]
                else:
                    seg_dx, seg_dy = 1.0, 0.0

                seg_len = max(np.sqrt(seg_dx**2 + seg_dy**2), 1e-6)
                ego_dx = ego_pos[0] - path[closest_idx, 0]
                ego_dy = ego_pos[1] - path[closest_idx, 1]
                lateral_error = (ego_dx * seg_dy - ego_dy * seg_dx) / seg_len

        return heading_error, lateral_error

    def _analyze_neighbors(self, agent_obs, ego_pos, ego_speed, ego_heading, ego_lane):
        """
        Analyze neighborhood vehicles.

        Returns:
            front_dist, front_rel_speed, rear_dist, left_lane_free, right_lane_free
        """
        front_dist = MAX_DETECT_DIST
        front_rel_speed = 0.0
        rear_dist = MAX_DETECT_DIST
        left_free = True
        right_free = True

        nvs = agent_obs.get("neighborhood_vehicle_states", {})
        positions = nvs.get("position", None)
        speeds = nvs.get("speed", None)
        lane_indices = nvs.get("lane_index", None)

        if positions is None or len(positions) == 0:
            return front_dist, front_rel_speed, rear_dist, left_free, right_free

        heading_vec = radians_to_vec(ego_heading)
        safety_dist = 15.0  # meters for lane-free check

        for j in range(len(positions)):
            nv_pos = positions[j]

            # Skip zero-padded entries
            if np.all(nv_pos[:2] == 0.0):
                continue

            dx = nv_pos[0] - ego_pos[0]
            dy = nv_pos[1] - ego_pos[1]
            dist = np.sqrt(dx**2 + dy**2)

            if dist < 0.5:  # skip self or very close
                continue

            nv_speed = float(speeds[j]) if speeds is not None else 0.0
            nv_lane = int(lane_indices[j]) if lane_indices is not None else -1

            # Forward projection (is this vehicle ahead or behind?)
            forward_proj = dx * heading_vec[0] + dy * heading_vec[1]

            # Same lane — front/rear detection
            if nv_lane == ego_lane:
                if forward_proj > 0 and dist < front_dist:
                    front_dist = dist
                    front_rel_speed = ego_speed - nv_speed
                elif forward_proj <= 0 and dist < rear_dist:
                    rear_dist = dist

            # Adjacent lanes — occupancy check
            if nv_lane == ego_lane + 1:  # left lane
                if dist < safety_dist:
                    left_free = False

            if nv_lane == ego_lane - 1:  # right lane
                if dist < safety_dist:
                    right_free = False

        return front_dist, front_rel_speed, rear_dist, left_free, right_free

    def _compute_reward(self, agent_obs, rl_action, ego_speed, terminated):
        """
        Compute RL reward.

        Components:
          + forward progress (speed-based)
          + alive bonus
          + outcome-based escape bonus (cleared blockage)
          + speed recovery bonus (moving faster after lane change)
          - collision penalty
          - off-road penalty
          - blocked penalty (stuck behind slow car with free lane)
          - unsafe proximity penalty
          - small lane-change execution cost
        """
        ego_state = agent_obs.get("ego_vehicle_state", {})
        events = agent_obs.get("events", {})
        speed = float(ego_state.get("speed", ego_speed))

        # Forward progress — reward for moving at good speed
        speed_reward = min(speed / SPEED_LIMIT, 1.0) * 1.5

        # Collision penalty
        collision = float(events.get("collisions", 0))
        collision_penalty = -10.0 * collision

        # Off-road penalty
        off_road = float(events.get("off_road", 0))
        off_road_penalty = -10.0 * off_road

        # Small execution cost to prevent oscillation (not a big deterrent)
        lane_change_penalty = 0.0
        if rl_action in (CHANGE_LEFT, CHANGE_RIGHT):
            lane_change_penalty = -0.05

        # ── Neighbor analysis for proximity + blocked detection ──
        nvs = agent_obs.get("neighborhood_vehicle_states", {})
        proximity_penalty = 0.0
        blocked_penalty = 0.0
        overtake_bonus = 0.0
        ego_pos = np.array(ego_state.get("position", [0, 0, 0]))
        ego_heading = float(ego_state.get("heading", 0.0))
        ego_lane = int(ego_state.get("lane_index", 0))

        positions = nvs.get("position", None)
        lane_idxs = nvs.get("lane_index", None)
        nv_speeds = nvs.get("speed", None)

        front_dist = MAX_DETECT_DIST
        front_speed = SPEED_LIMIT
        left_free = True
        right_free = True

        if positions is not None:
            heading_vec = radians_to_vec(ego_heading)
            for j in range(len(positions)):
                nv_pos = positions[j]
                if np.all(nv_pos[:2] == 0.0):
                    continue
                nv_lane = int(lane_idxs[j]) if lane_idxs is not None else -1
                nv_spd = float(nv_speeds[j]) if nv_speeds is not None else SPEED_LIMIT
                dx = nv_pos[0] - ego_pos[0]
                dy = nv_pos[1] - ego_pos[1]
                forward = dx * heading_vec[0] + dy * heading_vec[1]
                dist = np.sqrt(dx**2 + dy**2)

                if nv_lane == ego_lane and forward > 0:
                    if dist < front_dist:
                        front_dist = dist
                        front_speed = nv_spd
                    if dist < 5.0:
                        proximity_penalty = -2.0

                if nv_lane == ego_lane + 1 and dist < 15.0:
                    left_free = False
                if nv_lane == ego_lane - 1 and dist < 15.0:
                    right_free = False

        # ── BLOCKED PENALTY ──
        # Penalize staying stuck when a free adjacent lane exists.
        is_blocked = (front_dist < 20.0) and (front_speed < speed * 0.8)
        can_change = (left_free and ego_lane < NUM_LANES - 1) or \
                     (right_free and ego_lane > 0)

        if is_blocked and can_change:
            if rl_action not in (CHANGE_LEFT, CHANGE_RIGHT):
                blocked_penalty = -1.0

        # ── OUTCOME-BASED OVERTAKE REWARD ──
        # Reward RESULTS, not actions. This prevents reward hacking.

        # 1. Escape bonus: was blocked last step, now have clear road ahead
        if (
            self._was_blocked
            and front_dist > 25.0
            and ego_lane != self._blocked_lane
        ):
            overtake_bonus += 1.5

        # 2. Speed recovery: was blocked, ego is now meaningfully faster
        if self._was_blocked and speed > self._prev_speed + 0.5:
            overtake_bonus += 0.5

        # ── Update outcome-tracking state for NEXT step ──
        self._was_blocked = is_blocked
        if is_blocked:
            self._blocked_lane = ego_lane
        self._prev_front_dist = front_dist
        self._prev_speed = speed

        repeated_action_penalty = 0.0

        if (
                rl_action == self._prev_rl_action
                and rl_action in (CHANGE_LEFT, CHANGE_RIGHT)
            ):
                repeated_action_penalty = -0.05
        self._prev_rl_action = rl_action
        # Alive bonus
        alive_bonus = 0.1

        # Total reward
        reward = (
            speed_reward
            + collision_penalty
            + off_road_penalty
            + lane_change_penalty
            + proximity_penalty
            + blocked_penalty
            + overtake_bonus
            + alive_bonus
            + repeated_action_penalty
        )

        return float(reward)

    @staticmethod
    def _normalize_angle(angle):
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def close(self):
        """Clean up SMARTS environment."""
        if self._smarts_env is not None:
            try:
                self._smarts_env.close()
            except Exception:
                pass
            self._smarts_env = None

    def render(self):
        """Rendering is handled by SMARTS Envision when headless=False."""
        pass
