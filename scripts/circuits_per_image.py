"""Fig. S2: accuracy versus the number R of circuits measured per image (28,000 training images,
random split: 3,500 test, 3,500 validation; seeds 0-2).  For each seed, R of the 20 circuits are
drawn at random once and the same R circuits are used for all images in training, validation and
testing.  Feature means and one common scale are estimated from the training images and the R
selected circuits only.
Readout: Eq. (4) with R circuit blocks.  No predictions are averaged.
usage: python circuits_per_image.py DEVICE [HIDDEN_WIDTH]"""
import json, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from qdt.data import results_dir
from qdt.preprocess import learning_features

D = "mps" if torch.backends.mps.is_available() else "cpu"
NR, V = 20, 156
H = int(sys.argv[2]) if len(sys.argv) > 2 else 64   # hidden width (default 64, Eq. (4))


class Net(nn.Module):
    def __init__(self, R):
        super().__init__()
        self.A, self.drop, self.C = nn.Linear(V, H), nn.Dropout(0.2), nn.Linear(R * H, 10)

    def forward(self, x):
        return self.C(self.drop(torch.relu(self.A(x))).flatten(1))


def fit(X, y, tr, va, seed, max_epochs=200, patience=15):
    torch.manual_seed(seed); m = Net(X.shape[1]).to(D)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best = (np.inf, None, 0)
    for ep in range(max_epochs):
        m.train()
        for b in tr[torch.randperm(len(tr), generator=g).to(D)].split(64):
            loss = Fn.cross_entropy(m(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = Fn.cross_entropy(m(X[va]), y[va]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
    m.load_state_dict(best[1]); return m


device = sys.argv[1]
F, y, _ = learning_features(device, "device"); F = F["T7"]
F = F.astype(np.float32)
Y = torch.tensor(y, device=D)
suffix = "" if H == 64 else f"_H{H}"
path = results_dir("learning_curve") / f"circuits_per_image_{device}{suffix}.json"
res = json.load(open(path)) if path.exists() else {}
for R in [1, 2, 5, 10, 20]:
    for seed in range(3):
        key = f"R{R}"
        if len(res.get(key, [])) > seed:
            continue
        perm = np.random.default_rng(seed).permutation(len(y))
        te, va, tr = (torch.tensor(a, device=D) for a in (perm[:3500], perm[3500:7000], perm[7000:]))
        sel = np.sort(np.random.default_rng(3000 + seed).permutation(NR)[:R])
        xs = F[:, sel]                      # only the R selected circuits enter preprocessing
        trn = perm[7000:]                   # means and common scale from the training images only
        xs = xs - xs[trn].mean(0)
        XR = torch.tensor(xs / xs[trn].std(), device=D)
        m = fit(XR, Y, tr, va, seed)
        m.eval()
        with torch.no_grad():
            acc = float((m(XR[te]).argmax(1) == Y[te]).float().mean() * 100)
        res.setdefault(key, []).append(acc)
        print(device, key, seed, sel.tolist(), round(acc, 2), flush=True)
        json.dump(res, open(path, "w"), indent=1)
