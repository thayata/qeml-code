"""Loading the published data (Zenodo) in the array layout used by the analysis scripts.

Set QEML_DATA to the directory holding seven_step_{device}.npz, zero_step_{device}.npz,
circuit.npz and pixels.npz (made by make_pixels.py from the original MNIST files).
Results are written below QEML_RESULTS (default ./results).
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import excluded

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("QEML_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("QEML_RESULTS", ROOT / "results"))


def results_dir(name):
    """Results go below $QEML_RESULTS/<name>, or $QEML_RESULTS/excluded/<name> with QEML_EXCLUDE=1."""
    p = RESULTS / ("excluded" if os.environ.get("QEML_EXCLUDE") == "1" else "") / name
    p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=None)
def _seven(device):
    with np.load(DATA / f"seven_step_{device}.npz") as d:
        return {k: d[k] for k in d.files}


def seven_step(device, exclude=None):
    """ids, y, time and X of shape (images, 20, 576): 156 local <Z> followed by the 420 <ZZ>
    (circuit.npz 'zz_pairs').  The <Z> of excluded qubits is set to zero for every image and
    circuit; after centering they carry no information."""
    d = _seven(device)
    X = np.concatenate([d["Z"], d["ZZ"]], 2)
    q = excluded(device, exclude)
    if q:
        X[:, :, q] = 0
    return {"ids": d["image_id"].astype(np.int64), "y": d["label"].astype(np.int64),
            "time": d["time"], "X": X}


def image_time(device):
    return _seven(device)["time"]


def order(device):
    """Image positions in reconstructed acquisition order."""
    return np.argsort(image_time(device), kind="stable")


@lru_cache(maxsize=None)
def zero_step(device):
    """Zero-step <Z> of the 98 data qubits for all 70,000 image IDs (row = image ID)."""
    with np.load(DATA / f"zero_step_{device}.npz") as d:
        assert (d["image_id"] == np.arange(len(d["image_id"]))).all()
        return d["Z"]


def zero_step_labels(device):
    with np.load(DATA / f"zero_step_{device}.npz") as d:
        return d["label"].astype(np.int64)


@lru_cache(maxsize=None)
def pixels():
    """14 x 14 images for all 70,000 image IDs (row = image ID)."""
    with np.load(DATA / "pixels.npz") as d:
        assert (d["image_id"] == np.arange(len(d["image_id"]))).all()
        return d["pixels"]


@lru_cache(maxsize=None)
def circuit():
    with np.load(DATA / "circuit.npz") as d:
        return {k: d[k] for k in d.files}


def zz_pairs_list():
    """The 420 (p, q) pairs of the <ZZ> columns: 176 nearest neighbours, then 244 next-nearest."""
    return [tuple(map(int, p)) for p in circuit()["zz_pairs"]]
