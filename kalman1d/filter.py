"""A one-dimensional constant-velocity Kalman filter, and a moving average to compare it with.

The filter keeps a position and a velocity with their uncertainties, predicts forward with the
constant-velocity model, then corrects with each noisy measurement. The gain it applies comes from the
ratio of predicted uncertainty to measurement noise, so it trusts whichever one is currently better.
That is the difference from a moving average, which weighs the last N samples equally forever.
"""
from __future__ import annotations


class KalmanFilter1D:
    def __init__(self, process_var: float = 0.01, measurement_var: float = 1.0, dt: float = 1.0,
                 position: float = 0.0, velocity: float = 0.0, uncertainty: float = 1.0):
        if process_var < 0:
            raise ValueError("process_var must not be negative")
        if measurement_var <= 0:
            raise ValueError("measurement_var must be positive")
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.process_var = process_var
        self.measurement_var = measurement_var
        self.dt = dt
        self.position = position
        self.velocity = velocity
        self.p00 = uncertainty
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = uncertainty

    def predict(self):
        dt = self.dt
        self.position += self.velocity * dt
        p00 = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11
        p01 = self.p01 + dt * self.p11
        p10 = self.p10 + dt * self.p11
        p11 = self.p11
        # process noise for an unknown acceleration, spread over position and velocity
        q = self.process_var
        self.p00 = p00 + q * dt ** 4 / 4
        self.p01 = p01 + q * dt ** 3 / 2
        self.p10 = p10 + q * dt ** 3 / 2
        self.p11 = p11 + q * dt ** 2

    def update(self, measurement: float):
        innovation_variance = self.p00 + self.measurement_var
        gain_position = self.p00 / innovation_variance
        gain_velocity = self.p10 / innovation_variance
        residual = measurement - self.position
        self.position += gain_position * residual
        self.velocity += gain_velocity * residual
        p00 = (1 - gain_position) * self.p00
        p01 = (1 - gain_position) * self.p01
        p10 = self.p10 - gain_velocity * self.p00
        p11 = self.p11 - gain_velocity * self.p01
        self.p00, self.p01, self.p10, self.p11 = p00, p01, p10, p11

    def step(self, measurement: float) -> float:
        self.predict()
        self.update(measurement)
        return self.position


def moving_average(series, window: int):
    """Trailing average of the last `window` values; the first values average what exists."""
    if window < 1:
        raise ValueError("window must be at least 1")
    values = list(series)
    out = []
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        out.append(total / min(index + 1, window))
    return out
