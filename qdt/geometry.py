"""Circuit geometry: data qubits, kick angles, coupling-graph distances."""
from collections import deque
from functools import lru_cache

import numpy as np

from .data import circuit

# data qubit k encodes pixel row k % 14, columns 2 (k // 14) and 2 (k // 14) + 1
QUBIT_LIST = [q + 20 * r for r in range(7) for q in range(1, 15)]


def kick_angles():
    """Kick angles theta_rq, shape (20, 156)."""
    return circuit()["kick_angle"]


@lru_cache(maxsize=None)
def _distances():
    n = 156
    adj = [[] for _ in range(n)]
    for a, b in circuit()["coupling_edges"]:
        adj[a].append(b); adj[b].append(a)
    D = np.full((n, n), -1, dtype=np.int64)
    for s in range(n):
        D[s, s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if D[s, v] < 0:
                    D[s, v] = D[s, u] + 1
                    dq.append(v)
    return D


def coupling_distances():
    """Graph distance between physical qubits on the 176-edge heavy-hex coupling graph."""
    return _distances().copy()


def zz_pairs():
    return [tuple(map(int, p)) for p in circuit()["zz_pairs"]]
