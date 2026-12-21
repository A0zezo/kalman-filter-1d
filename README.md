# kalman-filter-1d

A one-dimensional constant-velocity Kalman filter with a position and a velocity, next to a moving average. The demo runs both on a noisy ramp and on a signal that reverses direction, and reports RMSE, which is where the moving average loses.

## Layout

```
kalman1d/filter.py     KalmanFilter1D, moving_average
tests/test_filter.py   6 tests
demo.py                the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
constant velocity, 100 steps (measurement noise sigma 3.0)
  raw measurements:      RMSE  2.822
  moving average (5):    RMSE  4.301
  moving average (15):   RMSE 13.422
  kalman filter:         RMSE  1.540
  final velocity estimate: 1.819

velocity reverses at step 60 (measurement noise sigma 3.0)
  raw measurements:      RMSE  3.215
  moving average (5):    RMSE  4.317
  moving average (15):   RMSE 11.240
  kalman filter:         RMSE  2.076
  final velocity estimate: -1.051
```

`python -m pytest -q`:

```
......                                                                   [100%]
6 passed in 0.01s
```

## What the numbers say

- Constant velocity with noise sigma 3: raw measurements RMSE 2.822, moving average of 5 4.301, of 15 13.422, Kalman 1.540. The final velocity estimate was 1.819 against a true 2.0.
- The moving averages do worse than the raw data because they lag a ramp: averaging the last 5 or 15 samples pulls the estimate backwards by half the window.
- When the signal reverses at step 60, Kalman RMSE is 2.076 against 3.215 raw, and the velocity estimate ends at -1.051, so it followed the turn.
- The filter converges to a constant: 100 measurements of 5.0 leave the estimate within 0.05 and the velocity near zero.

## Limits

- One dimension and a constant-velocity model. No control input, no acceleration state, no nonlinear motion without lying to the model.
- The process and measurement variances are hand-tuned for these demos. A wrong ratio is the usual reason a Kalman filter behaves badly, and nothing here estimates them.
- Missing measurements are not handled: every step needs a value.
- Filtering only. There is no RTS smoother, so the estimates are causal and lag on sharp turns, which the reversal case shows.
- The covariance update assumes a scalar measurement, which is true here by construction.
