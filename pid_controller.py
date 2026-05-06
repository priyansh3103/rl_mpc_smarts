import numpy as np


class PIDSpeedController:
    def __init__(
        self,
        kp=0.25,
        ki=0.01,
        kd=0.04,
        dt=0.1,
        integral_limit=10.0,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt

        self.integral = 0.0
        self.prev_error = 0.0
        self.integral_limit = integral_limit

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, target_speed, current_speed):
        error = target_speed - current_speed

        self.integral += error * self.dt
        self.integral = np.clip(
            self.integral,
            -self.integral_limit,
            self.integral_limit,
        )

        derivative = (error - self.prev_error) / self.dt

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        self.prev_error = error

        if output >= 0:
            throttle = np.clip(output / 3.0, 0.0, 1.0)
            brake = 0.0
        else:
            throttle = 0.0
            brake = np.clip(-output / 3.0, 0.0, 1.0)

        return throttle, brake, output