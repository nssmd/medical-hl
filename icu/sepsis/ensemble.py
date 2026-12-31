"""R24 scoring components. The threshold belongs only to the recorded protocol."""

import torch
from . import evolve, opus

# Scores standardized on the set A calibration split before combination.
SPECS = (
    (evolve, 0.75, -1.440082222440369, 1.545251113910898),
    (opus, 0.25, -0.005689747703650102, 0.07358686801925429),
)
CUTOFF = 0.6047001459604175


@torch.no_grad()
def fit(x, y):
    if x.ndim != 2 or x.size(1) != 40 or y.shape != (len(x), 3) or not x.is_cuda:
        raise ValueError("Expected CUDA tensors (hours,40) and (hours,3)")
    states = []
    for algorithm, *_ in SPECS:
        torch.manual_seed(8021)
        states.append(algorithm.fit(x, y))
    return states


@torch.no_grad()
def predict(q, states):
    if q.ndim != 3 or tuple(q.shape[1:]) != (48, 40) or len(states) != 2:
        raise ValueError(
            "Expected a batch of trailing 48-hour windows and two fitted states"
        )
    return sum(
        w * (algorithm.predict(q, state).double() - mu) / sd
        for (algorithm, w, mu, sd), state in zip(SPECS, states)
    )
