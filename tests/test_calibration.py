"""Tests src/calibration.py on small synthetic examples with known answers.

Run from the repo root:  python tests/test_calibration.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.calibration import ece, fit_temperature, nll, reliability_bins, softmax


def main():
    rng = np.random.default_rng(0)

    # softmax: rows sum to 1, and huge logits do not overflow
    p = softmax(np.array([[1000.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1) and np.isfinite(p).all()
    assert np.allclose(p[1], 1 / 3)
    print("[PASS] softmax is stable and sums to 1")

    # NLL of a uniform guess over 7 classes is log(7)
    uniform = np.full((10, 7), 1 / 7)
    assert abs(nll(uniform, np.zeros(10, dtype=int)) - np.log(7)) < 1e-9
    print("[PASS] NLL of uniform predictions = log(7)")

    # a model whose labels are drawn from its own probabilities is calibrated: ECE close to 0
    logits = rng.normal(size=(20000, 7)) * 2
    probs = softmax(logits)
    labels = np.array([rng.choice(7, p=row) for row in probs])
    assert ece(probs, labels) < 0.02, ece(probs, labels)
    print(f"[PASS] calibrated model: ECE = {ece(probs, labels):.4f} (should be near 0)")

    # the same model made over-confident (logits x3): ECE is large, and temperature scaling repairs it
    over_logits = logits * 3
    over_ece = ece(softmax(over_logits), labels)
    assert over_ece > 0.1, over_ece
    t = fit_temperature(over_logits, labels)
    fixed = softmax(over_logits, t)
    assert 2.7 < t < 3.3, t
    assert ece(fixed, labels) < 0.02 and nll(fixed, labels) < nll(softmax(over_logits), labels)
    print(f"[PASS] over-confident model: ECE {over_ece:.3f}, fitted T = {t:.2f} (true 3), ECE after = {ece(fixed, labels):.4f}")

    # a known tiny example: 4 predictions, 3 confident-and-right, 1 confident-and-wrong
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.9, 0.1]])
    labels = np.array([0, 0, 0, 1])
    assert abs(ece(probs, labels) - abs(0.75 - 0.9)) < 1e-9   # all in one bin: |accuracy - confidence|
    bins = reliability_bins(probs, labels)
    assert sum(b[0] for b in bins) == 4 and len(bins) == 15
    print("[PASS] hand-computed ECE and bin counts")

    # temperature scaling never changes the predicted class
    logits = rng.normal(size=(500, 7))
    assert (softmax(logits, 2.5).argmax(1) == logits.argmax(1)).all()
    print("[PASS] temperature does not change predictions")

    print("ALL CALIBRATION TESTS PASSED")


if __name__ == "__main__":
    main()
