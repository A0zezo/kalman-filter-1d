import math
import random

import pytest

from kalman1d import KalmanFilter1D, moving_average


def test_converges_to_a_constant_measurement():
    kalman = KalmanFilter1D(process_var=0.001, measurement_var=4.0)
    for _ in range(100):
        estimate = kalman.step(5.0)
    assert estimate == pytest.approx(5.0, abs=0.05)
    assert kalman.velocity == pytest.approx(0.0, abs=0.05)


def test_tracks_a_constant_velocity_line():
    kalman = KalmanFilter1D(process_var=0.01, measurement_var=1.0)
    for step in range(1, 101):
        kalman.step(3.0 * step)
    assert kalman.velocity == pytest.approx(3.0, abs=0.2)


def test_beats_the_raw_measurements_on_noisy_data():
    rng = random.Random(2)
    truth = [2.0 * step for step in range(200)]
    noisy = [value + rng.gauss(0, 3.0) for value in truth]
    kalman = KalmanFilter1D(process_var=0.05, measurement_var=9.0)
    estimates = [kalman.step(value) for value in noisy]
    raw_error = math.sqrt(sum((n - t) ** 2 for n, t in zip(noisy, truth)) / len(truth))
    filtered_error = math.sqrt(sum((e - t) ** 2 for e, t in zip(estimates, truth)) / len(truth))
    assert filtered_error < raw_error * 0.8


def test_moving_average_math():
    assert moving_average([1, 2, 3, 4, 5], 3) == [1.0, 1.5, 2.0, 3.0, 4.0]
    assert moving_average([], 3) == []
    assert moving_average([2, 2, 2], 1) == [2.0, 2.0, 2.0]


def test_uncertainty_shrinks_with_measurements():
    kalman = KalmanFilter1D(process_var=0.0, measurement_var=1.0)
    before = kalman.p00
    kalman.predict()
    kalman.update(1.0)
    assert kalman.p00 < before + 1e-9


def test_validation():
    with pytest.raises(ValueError):
        KalmanFilter1D(process_var=-1)
    with pytest.raises(ValueError):
        KalmanFilter1D(measurement_var=0)
    with pytest.raises(ValueError):
        KalmanFilter1D(dt=0)
    with pytest.raises(ValueError):
        moving_average([1, 2], 0)
