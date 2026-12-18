"""Data loading: HAM10000 (main) and MedMNIST (optional second dataset).

Images are returned as float tensors in [0, 1]. ImageNet normalisation is NOT
applied here: it lives inside the model wrapper (models.NormalizedModel) so
attacks operate in [0, 1] pixel space.

HAM10000 has no official public split and several images per lesion, so we make
our own split GROUPED BY lesion_id (no lesion appears in two splits), stratified
by diagnosis, with a fixed seed. The split is written to disk and reported.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .utils import seed_worker

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # fixed order = label index
HAM_NAMES = {
    "akiec": "actinic keratosis / Bowen's", "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis-like", "df": "dermatofibroma", "mel": "melanoma",
    "nv": "melanocytic nevus", "vasc": "vascular lesion",
}
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------
# HAM10000
# ----------------------------------------------------------------------------
def _find_images(root: str) -> dict:
    """image_id -> path, searching recursively (Kaggle stores two part folders)."""
    paths = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".jpg"):
                paths[os.path.splitext(f)[0]] = os.path.join(dirpath, f)
    return paths


def _find_metadata(root: str):
    """Return the path of HAM10000_metadata.csv, or None. Looks under `root` first,
    then under /kaggle/input in case Kaggle mounted the dataset somewhere else."""
    for base in (root, "/kaggle/input"):
        if not os.path.isdir(base):
            continue
        for dirpath, _, files in os.walk(base):
            if "HAM10000_metadata.csv" in files:
                return os.path.join(dirpath, "HAM10000_metadata.csv")
    return None


def _read_meta(root: str):
    """Returns (metadata table, folder that holds the csv and the image folders)."""
    meta_path = _find_metadata(root)
    if meta_path is None:
        seen = os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else "no /kaggle/input"
        raise FileNotFoundError(f"HAM10000_metadata.csv not found under {root}. "
                                f"Contents of /kaggle/input: {seen}")
    meta = pd.read_csv(meta_path)
    missing = {"lesion_id", "image_id", "dx"} - set(meta.columns)
    if missing:
        raise ValueError(f"metadata is missing columns {missing}")
    unknown = set(meta["dx"]) - set(HAM_CLASSES)
    if unknown:
        raise ValueError(f"unexpected diagnosis labels {unknown}")
    return meta, os.path.dirname(meta_path)


def make_lesion_split(meta: pd.DataFrame, seed: int = 0,
                      fracs=(0.7, 0.1, 0.2)) -> pd.DataFrame:
    """Add a 'split' column. Grouped by lesion_id, stratified by dx, deterministic.

    Uses 10 folds of StratifiedGroupKFold and hands whole folds to splits, so the
    fractions must be multiples of 0.1. Class balance per split is approximate.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = 10
    counts = [round(f * n_folds) for f in fracs]
    assert sum(counts) == n_folds and all(abs(f * n_folds - c) < 1e-6
                                          for f, c in zip(fracs, counts)), \
        "fracs must be multiples of 0.1 and sum to 1"
    meta = meta.copy().reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(meta), dtype=int)
    for k, (_, idx) in enumerate(skf.split(meta, meta["dx"], groups=meta["lesion_id"])):
        fold[idx] = k
    bounds = np.cumsum(counts)
    meta["split"] = [SPLITS[int(np.searchsorted(bounds, f, side="right"))] for f in fold]
    return meta


def split_report(meta: pd.DataFrame) -> dict:
    """Sizes, per-class counts and the lesion-leakage check (must be 0)."""
    lesion_splits = meta.groupby("lesion_id")["split"].nunique()
    return {
        "n_images": {s: int((meta["split"] == s).sum()) for s in SPLITS},
        "n_lesions": {s: int(meta.loc[meta["split"] == s, "lesion_id"].nunique()) for s in SPLITS},
        "class_counts": {s: {c: int(((meta["split"] == s) & (meta["dx"] == c)).sum())
                             for c in HAM_CLASSES} for s in SPLITS},
        "lesions_in_more_than_one_split": int((lesion_splits > 1).sum()),
    }


def _load_resized(path: str, size: int) -> np.ndarray:
    """Resize shorter side to `size` (aspect kept), then center-crop to size x size."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))),
                       Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        im = im.crop((left, top, left + size, top + size))
        return np.asarray(im, dtype=np.uint8)  # H, W, 3


class HAM10000(Dataset):
    """In-memory uint8 images + int labels for one split."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, train_aug: bool):
        self.images, self.labels, self.train_aug = images, labels, train_aug

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i].float() / 255.0
        if self.train_aug:
            if torch.rand(1).item() < 0.5:
                x = x.flip(-1)
            if torch.rand(1).item() < 0.5:
                x = x.flip(-2)
        return x, int(self.labels[i])


def prepare_ham10000(root: str, size: int, cache_dir: str = "cache",
                     split_dir: str = "results/splits", split_seed: int = 0,
                     fracs=(0.7, 0.1, 0.2), num_threads: int = 4):
    """Build (or load from cache) the resized image tensor and the split table.

    Returns (meta_with_split, uint8 tensor [N,3,size,size] aligned with meta rows).
    """
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(split_dir, exist_ok=True)
    meta, data_dir = _read_meta(root)
    meta = make_lesion_split(meta, seed=split_seed, fracs=fracs)

    split_path = os.path.join(split_dir, f"ham10000_seed{split_seed}.csv")
    meta[["image_id", "lesion_id", "dx", "split"]].to_csv(split_path, index=False)

    cache_path = os.path.join(cache_dir, f"ham10000_{size}.npy")
    ids_path = os.path.join(cache_dir, f"ham10000_{size}_ids.txt")
    ids = meta["image_id"].tolist()
    if os.path.exists(cache_path) and os.path.exists(ids_path):
        with open(ids_path) as f:
            cached_ids = f.read().split()
        if cached_ids == ids:
            return meta, torch.from_numpy(np.load(cache_path))

    paths = _find_images(data_dir)
    missing = [i for i in ids if i not in paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in metadata not found, "
                                f"e.g. {missing[:3]}")
    with ThreadPoolExecutor(num_threads) as ex:
        arrs = list(ex.map(lambda i: _load_resized(paths[i], size), ids))
    images = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
    np.save(cache_path, images.numpy())
    with open(ids_path, "w") as f:
        f.write("\n".join(ids))
    return meta, images


def _ham_split(cfg: dict, split: str, size: int, train_aug: bool) -> Dataset:
    meta, images = prepare_ham10000(
        cfg["data_root"], size, cfg.get("cache_dir", "cache"),
        cfg.get("split_dir", "results/splits"), cfg.get("split_seed", 0))
    mask = (meta["split"] == split).to_numpy().copy()
    labels = torch.tensor([HAM_CLASSES.index(d) for d in meta["dx"]], dtype=torch.long)
    return HAM10000(images[torch.from_numpy(mask)], labels[torch.from_numpy(mask)], train_aug)


# ----------------------------------------------------------------------------
# MedMNIST (optional second dataset)
# ----------------------------------------------------------------------------
class _Squeezed(Dataset):
    """MedMNIST labels have shape (1,); return a scalar int instead."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, int(y[0])


def _medmnist_split(name: str, split: str, size: int, root: str, train_aug: bool) -> Dataset:
    import medmnist
    from medmnist import INFO
    from torchvision import transforms

    cls = getattr(medmnist, INFO[name]["python_class"])
    os.makedirs(root, exist_ok=True)  # medmnist refuses to create the root itself
    tfs = []
    if split == "train" and train_aug:
        tfs += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    tfs.append(transforms.ToTensor())
    ds = cls(split=split, transform=transforms.Compose(tfs), download=True,
             size=size, root=root, as_rgb=True)
    return _Squeezed(ds)


# ----------------------------------------------------------------------------
# Public API (driven by the config dict)
# ----------------------------------------------------------------------------
def dataset_info(name: str) -> dict:
    if name == "ham10000":
        return {"n_classes": len(HAM_CLASSES), "task": "multi-class",
                "labels": {str(i): HAM_NAMES[c] for i, c in enumerate(HAM_CLASSES)}}
    from medmnist import INFO
    info = INFO[name]
    return {"n_classes": len(info["label"]), "task": info["task"], "labels": info["label"]}


def get_split(cfg: dict, split: str, size: int = None, train_aug: bool = False) -> Dataset:
    assert split in SPLITS
    size = size or cfg["img_size"]
    if cfg["dataset"] == "ham10000":
        return _ham_split(cfg, split, size, train_aug)
    return _medmnist_split(cfg["dataset"], split, size, cfg["data_root"], train_aug)


def get_group_ids(cfg: dict, split: str) -> np.ndarray:
    """One group id per sample of a split, in the same order as the dataset.

    For HAM10000 the group is the lesion: photos of one lesion are not independent, so
    confidence intervals resample whole lesions. Other datasets: every image is its own group.
    """
    if cfg["dataset"] != "ham10000":
        return np.arange(len(get_split(cfg, split)))
    meta, _ = prepare_ham10000(cfg["data_root"], cfg["img_size"], cfg.get("cache_dir", "cache"),
                               cfg.get("split_dir", "results/splits"), cfg.get("split_seed", 0))
    return meta.loc[meta["split"] == split, "lesion_id"].to_numpy()


def get_loader(cfg: dict, split: str, batch_size: int, size: int = None,
               num_workers: int = 0) -> DataLoader:
    train = split == "train"
    g = torch.Generator()
    g.manual_seed(cfg.get("seed", 0))
    return DataLoader(
        get_split(cfg, split, size, train_aug=train),
        batch_size=batch_size, shuffle=train, drop_last=False,
        num_workers=num_workers, worker_init_fn=seed_worker, generator=g,
        pin_memory=torch.cuda.is_available(),
    )
