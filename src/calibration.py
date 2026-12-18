"""Calibration metrics: does a model's confidence match how often it is right?

Everything here works on plain numpy arrays:
    logits: (N, classes) raw model outputs        labels: (N,) true class numbers
    probs:  (N, classes) probabilities (each row sums to 1)
"""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)  # subtract the max so exp() cannot overflow
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs, labels):
    """Negative log-likelihood: the average of -log(probability given to the true class)."""
    p_true = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))


def reliability_bins(probs, labels, n_bins=15):
    """Sort predictions into equal-width confidence bins.

    Returns a list of (count, accuracy, mean_confidence), one per bin. Confidence is the
    probability of the predicted class ("top-label" calibration).
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bin_of = np.minimum((confidence * n_bins).astype(int), n_bins - 1)  # confidence 1.0 -> last bin
    bins = []
    for b in range(n_bins):
        in_bin = bin_of == b
        count = int(in_bin.sum())
        if count == 0:
            bins.append((0, 0.0, 0.0))
        else:
            bins.append((count, float(correct[in_bin].mean()), float(confidence[in_bin].mean())))
    return bins


def ece(probs, labels, n_bins=15):
    """Expected calibration error: the gap between confidence and accuracy, averaged over bins."""
    n = len(labels)
    return float(sum(count / n * abs(acc - conf)
                     for count, acc, conf in reliability_bins(probs, labels, n_bins)))


def fit_temperature(val_logits, val_labels):
    """Find the temperature T that minimises NLL on the validation set.

    Dividing logits by T > 1 makes the model less confident, T < 1 more confident. It never
    changes which class is predicted, only how sure the model sounds.
    """
    def loss(log_t):
        return nll(softmax(val_logits, np.exp(log_t)), val_labels)

    result = minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded")  # search log(T) in [0.05, 20]
    return float(np.exp(result.x))
