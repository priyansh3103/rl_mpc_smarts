import numpy as np
import matplotlib.pyplot as plt
from mpc_controller import mpc_controller

DT = 0.1
L = 2.5
N = 10


def simulate_mpc():
    # Initial state
    state = np.array([0.0, 0.0, 5.0, 0.0])

    # --------------------------------------------------
    # 1. BUILD GLOBAL PATH (IMPORTANT FIX)
    # --------------------------------------------------
    theta = np.linspace(0, np.pi/2, 100)   # long path
    radius = 20

    # Make path START at current position
    x_path = state[0] + radius * (1 - np.cos(theta))
    y_path = state[1] + radius * np.sin(theta)

    v_ref = 5.0
    traj = []

    # --------------------------------------------------
    # 2. SIMULATION LOOP
    # --------------------------------------------------
    for t in range(60):

        # ----------------------------------------------
        # Find closest point on path
        # ----------------------------------------------
        dists = (x_path - state[0])**2 + (y_path - state[1])**2
        closest_idx = np.argmin(dists)

        # LOOKAHEAD (critical)
        lookahead = 5   # tune: 3–8 works well
        idx = min(closest_idx + lookahead, len(x_path) - 1)

        # ----------------------------------------------
        # Extract local horizon
        # ----------------------------------------------
        x_ref_local = x_path[idx:idx+N]
        y_ref_local = y_path[idx:idx+N]

        if t < 20:  # log only first 20 steps to avoid clutter
            print(f"\nStep {t}")
            print(f"State: x={state[0]:.2f}, y={state[1]:.2f}, v={state[2]:.2f}, theta={state[3]:.2f}")
            print(f"Ref[0]: x={x_ref_local[0]:.2f}, y={y_ref_local[0]:.2f}")
            print(f"Ref[1]: x={x_ref_local[1]:.2f}, y={y_ref_local[1]:.2f}")
        # ----------------------------------------------
        # Pad if needed
        # ----------------------------------------------
        if len(x_ref_local) == 0:
            x_ref_local = np.full(N, state[0])
            y_ref_local = np.full(N, state[1])
        elif len(x_ref_local) < N:
            pad_x = np.full(N - len(x_ref_local), x_ref_local[-1])
            pad_y = np.full(N - len(y_ref_local), y_ref_local[-1])
            x_ref_local = np.concatenate([x_ref_local, pad_x])
            y_ref_local = np.concatenate([y_ref_local, pad_y])

        # ----------------------------------------------
        # Compute heading reference
        # ----------------------------------------------
        theta_ref_local = np.zeros(N)
        for k in range(N - 1):
            dx = x_ref_local[k+1] - x_ref_local[k]
            dy = y_ref_local[k+1] - y_ref_local[k]
            theta_ref_local[k] = np.arctan2(dy, dx)

        theta_ref_local[-1] = theta_ref_local[-2]

        # ----------------------------------------------
        # Solve MPC
        # ----------------------------------------------
        control = mpc_controller(
            state,
            (x_ref_local, y_ref_local, theta_ref_local, v_ref)
        )

        a, delta = control

        # ----------------------------------------------
        # Simulate vehicle forward
        # ----------------------------------------------
        x, y, v, th = state

        x += v * np.cos(th) * DT
        y += v * np.sin(th) * DT
        v += a * DT
        th += (v / L) * np.tan(delta) * DT

        state = np.array([x, y, v, th])
        traj.append([x, y])

    traj = np.array(traj)

    # --------------------------------------------------
    # 3. PLOT
    # --------------------------------------------------
    plt.plot(x_path, y_path, 'r--', label='reference')
    plt.plot(traj[:, 0], traj[:, 1], 'b', label='mpc')
    plt.legend()
    plt.title("MPC Standalone Test")
    plt.axis('equal')
    plt.show()


if __name__ == "__main__":
    simulate_mpc()