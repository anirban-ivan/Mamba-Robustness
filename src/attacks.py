"""Adversarial attacks and the helpers around them.

All attacks work on images in [0, 1] pixel space (ImageNet normalisation is inside the model),
so "eps = 4/255" really means "each pixel may change by at most 4 of 255 brightness levels".
The model must be in eval mode and in fp32.
"""
import numpy as np
import torch
import torch.nn.functional as F


def pgd_attack(model, x, y, eps, steps=40, step_size=None, generator=None):
    """L-infinity PGD with a random start (Madry et al.), maximising the cross-entropy loss.

    x: (B, 3, H, W) images in [0, 1];  y: (B,) true labels;  eps: largest allowed change per pixel.
    Each step moves every pixel by step_size in the direction that raises the loss, then projects
    back into the eps-ball around the original image and into [0, 1].

    A sample counts as broken if ANY iterate along the way is misclassified, and that iterate is
    what we return (it is a real image inside the eps-ball). Samples never fooled get the last iterate.
    Returns the adversarial images, same shape as x.
    """
    assert not model.training, "put the model in eval mode before attacking it"
    x = x.detach()
    if eps == 0:
        return x.clone()
    if step_size is None:
        step_size = 2.5 * eps / steps          # the usual choice: enough total movement to reach any corner
    start = (torch.rand(x.shape, generator=generator, device=x.device) * 2 - 1) * eps
    x_adv = (x + start).clamp(0, 1)
    best = x_adv.clone()
    fooled = torch.zeros(len(x), dtype=torch.bool, device=x.device)

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y, reduction="sum")
        grad, = torch.autograd.grad(loss, x_adv)
        if not torch.isfinite(grad).all():
            raise RuntimeError("the gradient has NaN or inf values, so the attack cannot be trusted")
        x_adv = x_adv.detach()
        newly = (logits.argmax(dim=1) != y) & ~fooled
        best[newly] = x_adv[newly]
        fooled |= newly
        x_adv = x_adv + step_size * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)

    with torch.no_grad():                       # the iterate produced by the last step
        newly = (model(x_adv).argmax(dim=1) != y) & ~fooled
    best[newly] = x_adv[newly]
    fooled |= newly
    best[~fooled] = x_adv[~fooled]
    return best.detach()


def check_perturbation(x, x_adv, eps):
    """Raise an error if x_adv is not a legal eps-perturbation of x (a safety net for every attack)."""
    biggest = (x_adv - x).abs().max().item()
    if biggest > eps + 1e-6:
        raise AssertionError(f"perturbation {biggest:.6f} is larger than eps {eps:.6f}")
    if x_adv.min().item() < 0 or x_adv.max().item() > 1:
        raise AssertionError("adversarial image is outside [0, 1]")


def select_subset(correct, labels, size, seed=0):
    """Choose the images every model classifies correctly, spread as evenly as possible over classes.

    correct: (n_models, N) bool, True where that model is right on the clean image.
    Returns sorted image numbers. Each class gets an equal share; a class with fewer eligible
    images gives all it has and the leftover share is split among the other classes.
    """
    labels = np.asarray(labels)
    eligible = np.asarray(correct).all(axis=0)
    classes = np.unique(labels)
    pools = {c: np.flatnonzero(eligible & (labels == c)) for c in classes}
    if sum(len(p) for p in pools.values()) <= size:
        return np.sort(np.concatenate(list(pools.values())))
    take = {c: 0 for c in classes}
    remaining = size
    open_classes = [c for c in classes if len(pools[c]) > 0]
    while remaining > 0 and open_classes:         # hand out one share at a time, evenly
        share = max(remaining // len(open_classes), 1)
        for c in list(open_classes):
            n = min(share, len(pools[c]) - take[c], remaining)
            take[c] += n
            remaining -= n
            if take[c] == len(pools[c]):
                open_classes.remove(c)
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(pools[c], size=take[c], replace=False) for c in classes if take[c] > 0]
    return np.sort(np.concatenate(chosen))


def group_bootstrap_ci(values, groups, n_boot=1000, seed=0):
    """95% confidence interval of the mean of `values`, resampling whole groups (lesions)."""
    values = np.asarray(values, dtype=np.float64)
    group_ids, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(group_ids))]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(members), size=len(members))
        means.append(values[np.concatenate([members[g] for g in chosen])].mean())
    return tuple(np.percentile(means, [2.5, 97.5]))
