"""Filter a noisy position signal, and compare against moving averages on two kinds of motion."""
import math
import random

from kalman1d import KalmanFilter1D, moving_average


def rmse(estimates, truth):
    return math.sqrt(sum((estimate - actual) ** 2 for estimate, actual in zip(estimates, truth)) / len(truth))


def run(name, truth, noise_sigma, seed):
    rng = random.Random(seed)
    measurements = [value + rng.gauss(0, noise_sigma) for value in truth]
    kalman = KalmanFilter1D(process_var=0.05, measurement_var=noise_sigma ** 2)
    filtered = [kalman.step(value) for value in measurements]
    average5 = moving_average(measurements, 5)
    average15 = moving_average(measurements, 15)
    print(f"{name} (measurement noise sigma {noise_sigma})")
    print(f"  raw measurements:      RMSE {rmse(measurements, truth):6.3f}")
    print(f"  moving average (5):    RMSE {rmse(average5, truth):6.3f}")
    print(f"  moving average (15):   RMSE {rmse(average15, truth):6.3f}")
    print(f"  kalman filter:         RMSE {rmse(filtered, truth):6.3f}")
    print(f"  final velocity estimate: {kalman.velocity:.3f}")
    print()


run("constant velocity, 100 steps", [2.0 * step for step in range(100)], 3.0, seed=1)

# the honest case: the object turns, and the filter has to catch up
truth = [2.0 * step if step < 60 else 120.0 - 1.0 * (step - 60) for step in range(120)]
run("velocity reverses at step 60", truth, 3.0, seed=2)
