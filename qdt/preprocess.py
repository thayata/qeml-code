"""Block centering, chronological split, encoded Bloch components."""
import numpy as np

from . import data as D

BLOCK = 500


def block_center(X, order):
    """Subtract each feature's mean within consecutive 500-image blocks in acquisition order."""
    G = np.empty_like(X)
    for b in range(0, len(order), BLOCK):
        ix = order[b:b + BLOCK]
        G[ix] = X[ix] - X[ix].mean(0)
    return G


def block_center_parts(X, order, parts):
    """Block-center each index set in `parts` separately (acquisition order within each set), so
    that no 500-image block mixes, e.g., training and test images."""
    G = np.zeros_like(X)
    for p in parts:
        sub = order[np.isin(order, p)]
        G[sub] = block_center(X, sub)[sub]
    return G


def temporal_split(order):
    """First 70% / next 10% / last 20% in acquisition order."""
    n = len(order)
    return order[: int(0.7 * n)], order[int(0.7 * n): int(0.8 * n)], order[int(0.8 * n):]


def bloch(img):
    """Bloch components (cos a, sin a cos f, sin a sin f) of the 98 data qubits, shape (N, 98, 3)."""
    k = np.arange(98)
    a = np.pi / 2 * img[:, k % 14, 2 * (k // 14)]; f = np.pi * img[:, k % 14, 2 * (k // 14) + 1]
    return np.stack([np.cos(a), np.sin(a) * np.cos(f), np.sin(a) * np.sin(f)], 2)


def load_centered(device, exclude):
    """Block-centered seven-step <Z> (N, 20, 156) float64, the 294 encoded Bloch components
    (cos a | sin a cos f | sin a sin f, each 98), labels, and acquisition order."""
    m = D.seven_step(device, exclude)
    o = D.order(device)
    X = block_center(m["X"][:, :, :156].astype(np.float64), o)
    img = D.pixels()[m["ids"]]
    k = np.arange(98)
    a = np.pi / 2 * img[:, k % 14, 2 * (k // 14)]; f = np.pi * img[:, k % 14, 2 * (k // 14) + 1]
    Bl = np.concatenate([np.cos(a), np.sin(a) * np.cos(f), np.sin(a) * np.sin(f)], 1)
    return X, Bl, m["y"], o


def learning_features(device, exclude):
    """Feature sets of the learning curves on the images of one device's seven-step campaign."""
    m = D.seven_step(device, exclude)
    ids, y = m["ids"], m["y"]
    zero = D.zero_step(device)[ids, :98].astype(np.float32)
    img = D.pixels()[ids]
    pix = img.reshape(len(ids), -1).astype(np.float32)
    k = np.arange(98)
    even = img[:, k % 14, 2 * (k // 14)].astype(np.float32)          # amplitude-encoded pixels
    exact = np.cos(np.pi / 2 * even).astype(np.float32)              # noiseless zero-step <Z>
    zz = m["X"].astype(np.float32)                                   # local Z + 420 <ZZ>
    q = set(D.excluded(device, exclude) or [])
    hit = [156 + i for i, (a, b) in enumerate(D.zz_pairs_list()) if a in q or b in q]
    zz[:, :, hit] = 0                                                # pairs touching an excluded qubit
    return {"T7": m["X"][:, :, :156].astype(np.float32), "T7ZZ": zz, "T7ZZnn": zz[:, :, :156 + 176], "zero": zero[:, None, :], "pixels": pix[:, None, :],
            "exact_zero": exact[:, None, :]}, y, m["time"]
