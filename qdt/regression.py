"""Ridge regressions used in the response and reconstruction analyses."""
import numpy as np


def quad(B):
    """Linear terms plus all products of two columns (including squares)."""
    n = B.shape[1]
    i, j = np.triu_indices(n)
    return np.concatenate([B, B[:, i] * B[:, j]], 1)


def heldout_r2(B, Y, tr, te, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Ridge with the penalty chosen per target on the last 20% of the training images.
    Returns the held-out score 1 - Var(residual)/Var(Y) per target and the weights."""
    B = B - B[tr].mean(0); Y = Y - Y[tr].mean(0)
    s = B[tr].std(0) + 1e-9; B = B / s
    fit, val = tr[:int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
    G, g = B[fit].T @ B[fit], B[fit].T @ Y[fit]
    err = np.stack([(Y[val] - B[val] @ np.linalg.solve(G + l * len(fit) * np.eye(len(G)), g)).var(0) for l in lams])
    best = np.array(lams)[err.argmin(0)]
    G, g = B[tr].T @ B[tr], B[tr].T @ Y[tr]
    W = np.zeros((B.shape[1], Y.shape[1]))
    for l in np.unique(best):
        c = best == l
        W[:, c] = np.linalg.solve(G + l * len(tr) * np.eye(len(G)), g[:, c])
    return 1 - (Y[te] - B[te] @ W).var(0) / Y[te].var(0), W / s[:, None]
