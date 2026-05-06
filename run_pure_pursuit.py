import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from smarts.core.agent_interface import AgentInterface, DoneCriteria
from smarts.core.controllers import ActionSpaceType
from smarts.core.utils.core_math import radians_to_vec
from smarts.sstudio.scenario_construction import build_scenarios

from pure_pursuit_controller import PurePursuitController
from pid_controller import PIDSpeedController
from utils import extract_ego_state, select_best_path, calculate_lateral_error


TARGET_SPEED = 8.0
MAX_STEPS = 3000


class Metrics:
    def __init__(self):
        self.positions = []
        self.speeds = []
        self.steerings = []
        self.rewards = []
        self.collisions = False
        self.offroad = False
        self.path_rejections = 0
        self.steering_saturation_count = 0
        self.target_indices = []
        self.closest_indices = []
        self.lateral_errors = []  # Cross-track error


metrics = Metrics()

pp_controller = PurePursuitController(
    wheelbase=2.5,
    min_lookahead=2.0,
    max_lookahead=6.0,
    lookahead_gain=0.18,
)

pid_controller = PIDSpeedController(
    kp=0.4,
    ki=0.02,
    kd=0.05,
)


scenario_dir = Path(
    "/home/ams-lab/Desktop/Priyansh_smarts/smarts_repo/scenarios/sumo/loop"
)

build_scenarios(scenarios=[str(scenario_dir)])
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
    headless=False,
)


obs, _ = env.reset()

print("\n" + "=" * 80)
print("PURE PURSUIT + PID CONTROLLER")
print("=" * 80)
for step in range(MAX_STEPS):
    agent_obs = obs.get("agent-007", {})

    ego = extract_ego_state(agent_obs)

    ego_x = ego["x"]
    ego_y = ego["y"]
    ego_speed = ego["speed"]
    ego_heading = ego["heading"]

    path_x, path_y, selected_path_idx, closest_idx = select_best_path(agent_obs, debug=(step < 20))

    if path_x is None:
        action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        metrics.path_rejections += 1
        curvature = 0.0
        steering = 0.0
        pp_debug = None
    else:
        steering, pp_debug = pp_controller.compute_steering(
            ego_x,
            ego_y,
            ego_heading,
            ego_speed,
            path_x,
            path_y,
            debug=(step < 20),
        )
        
        dx1 = path_x[1] - path_x[0]
        dy1 = path_y[1] - path_y[0]

        dx2 = path_x[2] - path_x[1]
        dy2 = path_y[2] - path_y[1]

        theta1 = np.arctan2(dy1, dx1)
        theta2 = np.arctan2(dy2, dx2)

        curvature = abs(theta2 - theta1)

        if curvature > 0.12:
            target_speed = 4.5
        elif curvature > 0.06:
            target_speed = 6.0
        else:
            target_speed = 8.0
        
        throttle, brake, pid_output = pid_controller.compute(
            target_speed,
            ego_speed,
        )

        action = np.array(
            [throttle, brake, steering],
            dtype=np.float32,
        )
        
        # Track steering saturation
        if abs(steering) > 0.95:
            metrics.steering_saturation_count += 1
        
        if pp_debug:
            metrics.target_indices.append(pp_debug.get('target_idx', -1))
        metrics.closest_indices.append(closest_idx)
        
        # Calculate lateral error (cross-track error)
        lateral_error, path_heading, closest_path_idx = calculate_lateral_error(
            ego_x, ego_y, ego_heading, path_x, path_y
        )
        metrics.lateral_errors.append(lateral_error)

    if step < 20:
        print("\n" + "=" * 60)
        print(f"STEP {step}")

        # =====================================================
        # EGO STATE
        # =====================================================

        print("\n[EGO]")
        print(f"Position: ({ego_x:.2f}, {ego_y:.2f})")
        print(f"Heading: {ego_heading:.3f}")
        print(f"Speed: {ego_speed:.2f}")

        ego_state = agent_obs.get("ego_vehicle_state", {})

        print(f"Lane index: {ego_state.get('lane_index', None)}")
        print(f"Lane id: {ego_state.get('lane_id', None)}")

        # =====================================================
        # PATH SELECTION
        # =====================================================

        print("\n[PATH SELECTION]")
        print(f"Selected path idx: {selected_path_idx}")
        print(f"Closest waypoint idx: {closest_idx}")

        if path_x is None:
            print("[WARNING] Path selection returned None (path rejected)")
        else:
            dist_to_path = np.sqrt(
                (path_x[0] - ego_x) ** 2 + (path_y[0] - ego_y) ** 2
            )

            print(f"Distance to first path point: {dist_to_path:.3f}")
            print(f"Path length: {len(path_x)} waypoints")

            print("\nFirst 5 path points:")

            for i in range(min(5, len(path_x))):
                print(f"{i}: ({path_x[i]:.2f}, {path_y[i]:.2f})")

            # =====================================================
            # TARGET WAYPOINT
            # =====================================================

            print("\n[TARGET]")
            print(
                f"Lookahead point: "
                f"({pp_debug['target_x']:.2f}, "
                f"{pp_debug['target_y']:.2f})"
            )

            print(
                f"Lookahead distance: "
                f"{pp_debug['lookahead_distance']:.2f}"
            )

            print(f"Alpha: {pp_debug['alpha']:.3f}")

            # =====================================================
            # CONTROL OUTPUT
            # =====================================================

            print("\n[CONTROL]")
            print(f"Steering: {steering:.3f}")
            print(f"Throttle: {action[0]:.3f}")
            print(f"Brake: {action[1]:.3f}")
            print(f"Curvature: {curvature:.4f}")

            # =====================================================
            # LATERAL ERROR
            # =====================================================

            lateral_error, path_heading, closest_path_idx = calculate_lateral_error(
                ego_x, ego_y, ego_heading, path_x, path_y
            )
            print("\n[LATERAL ERROR]")
            print(f"Cross-track error: {lateral_error:.3f}m (+ = left, - = right)")
            print(f"Closest path idx: {closest_path_idx}")

            # =====================================================
            # FORWARD PROJECTION
            # =====================================================

            target_dx = pp_debug["target_x"] - ego_x
            target_dy = pp_debug["target_y"] - ego_y

            heading_vec = radians_to_vec(ego_heading)
            forward_proj = (
                target_dx * heading_vec[0]
                + target_dy * heading_vec[1]
            )

            print("\n[FORWARD CHECK]")
            print(f"Forward projection: {forward_proj:.3f}")


    obs, reward, terminated, truncated, info = env.step(
        {"agent-007": action}
    )

    reward_val = reward.get("agent-007", 0.0)

    metrics.positions.append([ego_x, ego_y])
    metrics.speeds.append(ego_speed)
    metrics.steerings.append(action[2])
    metrics.rewards.append(reward_val)

    events = agent_obs.get("events", {})

    if events.get("collisions"):
        metrics.collisions = True

    if events.get("off_road"):
        metrics.offroad = True


    if step % 25 == 0:
        print(
            f"Step {step:3d} | "
            f"x={ego_x:7.2f} | "
            f"y={ego_y:7.2f} | "
            f"speed={ego_speed:6.2f} | "
            f"steer={action[2]:6.3f}"
        )

    done = (
        terminated.get("agent-007", False)
        or truncated.get("agent-007", False)
    )

    if done:
        print(f"Episode ended at step {step}")
        break

    time.sleep(0.03)


env.close()


positions = np.array(metrics.positions)

plt.figure(figsize=(10, 10))
plt.plot(positions[:, 0], positions[:, 1], label="ego trajectory")
plt.legend()
plt.axis("equal")
plt.grid(True)
plt.title("Pure Pursuit Trajectory")
plt.show()


print("\n" + "=" * 80)
print("FINAL METRICS")
print("=" * 80)
print(f"Collision: {metrics.collisions}")
print(f"Offroad: {metrics.offroad}")
print(f"Average speed: {np.mean(metrics.speeds):.2f}")
print(f"Total reward: {np.sum(metrics.rewards):.2f}")
print(f"Path rejections: {metrics.path_rejections}")
print(f"Steering saturation events: {metrics.steering_saturation_count}")
if metrics.target_indices:
    print(f"Average target index: {np.mean(metrics.target_indices):.1f}")
if metrics.closest_indices:
    print(f"Average closest index: {np.mean(metrics.closest_indices):.1f}")
if metrics.lateral_errors:
    print(f"\n[LATERAL ERROR ANALYSIS]")
    print(f"Mean lateral error: {np.mean(metrics.lateral_errors):.4f}m")
    print(f"Std lateral error: {np.std(metrics.lateral_errors):.4f}m")
    print(f"Max lateral error: {np.max(np.abs(metrics.lateral_errors)):.4f}m")
    print(f"RMS lateral error: {np.sqrt(np.mean(np.array(metrics.lateral_errors)**2)):.4f}m")