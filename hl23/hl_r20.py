"""One fit per training archive. Requires float32 CUDA waveforms and zero-based labels."""
import torch
from . import univariate, short_sample, multivariate

@torch.no_grad()
def fit(x, y):
    """Fit [records, channels, samples] against [records]."""
    n, d, t = x.shape
    assert x.is_cuda and y.device == x.device and x.dtype == torch.float32
    assert y.dtype == torch.long and y.shape == (n,)
    classes = int(y.max()) + 1
    assert classes > 1 and torch.equal(y.unique(), torch.arange(classes, device=y.device))
    branch = multivariate if d > 1 else short_sample if t >= 600 and n <= 6 * classes else univariate
    return branch.__name__.split('.')[-1], (d, t), branch.fit(x, y)

@torch.no_grad()
def predict(q, state):
    """Return class scores. Use argmax for a label, not as calibrated risk."""
    name, shape, fitted = state
    assert q.is_cuda and q.dtype == torch.float32 and q.shape[1:] == shape
    branch = {m.__name__.split('.')[-1]: m for m in (univariate, short_sample, multivariate)}[name]
    return torch.cat([branch.predict(batch, fitted) for batch in q.split(128)])
