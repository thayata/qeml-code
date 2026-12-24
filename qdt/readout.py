"""Readout of Eq. (4): h_r = ReLU(A z_r + c1) with A shared over realizations,
logits = C [h_1; ...; h_R] + c2, dropout 0.2.  Training: AdamW (lr 1e-3, weight decay 1e-4),
batch 64, up to 200 epochs, early stopping on validation cross-entropy (patience 15).

R (realizations), V (features per realization) and H (hidden units) are module-level settings,
set by each script before building a model."""
import numpy as np
import torch
from torch import nn

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
R, V, H = 20, 156, 64


class Readout(nn.Module):
    def __init__(self, n_dev=1):
        super().__init__()
        self.A = nn.ModuleList([nn.Linear(V, H) for _ in range(n_dev)])
        self.drop = nn.Dropout(0.2)
        self.B = nn.Linear(R * H, 10)

    def forward(self, x, dev):
        h = torch.zeros(x.shape[0], R, H, device=x.device)
        for d, A in enumerate(self.A):
            m = (dev == d) if len(self.A) > 1 else torch.ones_like(dev, dtype=torch.bool)
            if m.any():
                h[m] = torch.relu(A(x[m]))
        return self.B(self.drop(h).flatten(1))


def fit(model, X, y, dev, tr, va, seed, lr=1e-3, max_epochs=200, patience=15):
    torch.manual_seed(seed)
    model = model.to(DEVICE)
    Xt, yt, dt = (torch.tensor(a, device=DEVICE) for a in (X, y, dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    tr_t = torch.tensor(tr, device=DEVICE)
    va_t = torch.tensor(va, device=DEVICE)
    g = torch.Generator().manual_seed(seed)
    best = (np.inf, None, 0)
    for ep in range(max_epochs):
        model.train()
        for b in tr_t[torch.randperm(len(tr), generator=g)].split(64):
            opt.zero_grad()
            loss_fn(model(Xt[b], dt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xt[va_t], dt[va_t]), yt[va_t]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    return model


def accuracy(model, X, y, dev, idx):
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X[idx], device=DEVICE), torch.tensor(dev[idx], device=DEVICE))
    return float((out.argmax(1).cpu().numpy() == y[idx]).mean() * 100)
