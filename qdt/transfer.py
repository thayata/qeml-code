"""Training routines for cross-device transfer (Fig. 4, SM Sec. S3)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import readout as P

D = P.DEVICE


def first_set(order, y, k):
    """Start of the target training period in acquisition order, extended until every digit has
    k images; returns these positions and the first k images of each digit."""
    cnt = np.zeros(10, int); n = 0
    while cnt.min() < k:
        cnt[y[order[n]]] += 1; n += 1
    L = order[:n]
    return L, np.concatenate([L[y[L] == c][:k] for c in range(10)])


def center_first(Xt, raw, L):
    """Target features: test period as batch-centered in Xt; the measured set L centered in
    max(1, |L| // 500) consecutive equal batches."""
    Z = Xt.copy()
    for b in np.array_split(L, max(1, len(L) // 500)):
        Z[b] = raw[b] - raw[b].mean(0)
    return Z


def joint(Fs, ys, tr, va, Ft, yt, idx, seed, max_epochs=200, patience=15):
    torch.manual_seed(seed)
    m = P.Readout().to(D)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xs_, Ys_ = torch.tensor(Fs, device=D), torch.tensor(ys, device=D)
    Xl, Yl = torch.tensor(Ft[idx], device=D), torch.tensor(yt[idx], device=D)
    g = torch.Generator().manual_seed(seed)
    tr_, va_ = torch.tensor(tr, device=D), torch.tensor(va, device=D)
    d0 = torch.zeros(128, dtype=torch.long, device=D)
    best = (np.inf, None, 0)
    for ep in range(max_epochs):
        m.train()
        for b in tr_[torch.randperm(len(tr), generator=g).to(D)].split(64):
            bl = torch.randint(len(idx), (64,), generator=g).to(D)
            x = torch.cat([Xs_[b], Xl[bl]]); y = torch.cat([Ys_[b], Yl[bl]])
            out = m(x, d0[:len(x)])
            loss = Fn.cross_entropy(out[:len(b)], y[:len(b)]) + Fn.cross_entropy(out[len(b):], y[len(b):])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = Fn.cross_entropy(m(Xs_[va_], torch.zeros(len(va), dtype=torch.long, device=D)), Ys_[va_]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
    m.load_state_dict(best[1]); return m


def fullsp(src, Ft, yt, idx, seed, mu, steps=500):
    m = P.Readout().to(D); m.load_state_dict(src.state_dict())
    ref = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xl, Yl = torch.tensor(Ft[idx], device=D), torch.tensor(yt[idx], device=D)
    g = torch.Generator().manual_seed(seed); bs = min(len(idx), 512)
    m.train()
    for _ in range(steps):
        b = torch.randperm(len(idx), generator=g)[:bs].to(D)
        loss = Fn.cross_entropy(m(Xl[b], torch.zeros(len(b), dtype=torch.long, device=D)), Yl[b])
        loss = loss + mu * sum(((p - ref[n]) ** 2).sum() for n, p in m.named_parameters())
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def train_fixed(Ft, yt, idx, seed, steps=500):
    """Readout from scratch on all labeled images idx; same schedule as fine-tuning."""
    torch.manual_seed(seed)
    m = P.Readout().to(D)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xl, Yl = torch.tensor(Ft[idx], device=D), torch.tensor(yt[idx], device=D)
    g = torch.Generator().manual_seed(seed); bs = min(len(idx), 512)
    d0 = torch.zeros(bs, dtype=torch.long, device=D)
    m.train()
    for _ in range(steps):
        b = torch.randperm(len(idx), generator=g)[:bs].to(D)
        loss = Fn.cross_entropy(m(Xl[b], d0[:len(b)]), Yl[b])
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def hidden(m, x):
    return torch.relu(m.A[0](x))                                   # (B, R, H)


def align(hs, ht):
    dm = ((hs.mean(0) - ht.mean(0)) ** 2).mean()
    cs = torch.einsum("bri,brj->rij", hs - hs.mean(0), hs - hs.mean(0)) / (len(hs) - 1)
    ct = torch.einsum("bri,brj->rij", ht - ht.mean(0), ht - ht.mean(0)) / (len(ht) - 1)
    return dm + ((cs - ct) ** 2).mean()


def fit_ha(Fs, ys, tr, va, Ft, tgt_idx, lam, seed, bs=256, max_epochs=200, patience=15):
    torch.manual_seed(seed)
    m = P.Readout().to(D)
    Xs, Ys, Xt = torch.tensor(Fs, device=D), torch.tensor(ys, device=D), torch.tensor(Ft[tgt_idx], device=D)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.CrossEntropyLoss(); g = torch.Generator().manual_seed(seed)
    trt, vat = torch.tensor(tr, device=D), torch.tensor(va, device=D)
    d0 = torch.zeros(len(ys), dtype=torch.long, device=D)
    best = (np.inf, None, 0)
    for ep in range(max_epochs):
        m.train()
        for b in trt[torch.randperm(len(trt), generator=g).to(D)].split(bs):
            if len(b) < 16:
                continue
            loss = lf(m(Xs[b], d0[b]), Ys[b])
            if lam > 0:
                bt = torch.randint(len(Xt), (len(b),), generator=g).to(D)
                loss = loss + lam * align(hidden(m, Xs[b]), hidden(m, Xt[bt]))
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lf(m(Xs[vat], d0[vat]), Ys[vat]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
    m.load_state_dict(best[1]); return m


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a):
        ctx.a = a; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.a * g, None


def feats(m, x):
    return torch.relu(m.A[0](x)).flatten(1)                      # (B, 1280)


class CDANDisc(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("Rf", torch.randn(1280, 1024, generator=g))
        self.register_buffer("Rp", torch.randn(10, 1024, generator=g))
        self.net = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 1))

    def forward(self, f, p):
        return self.net((f @ self.Rf) * (p @ self.Rp) / np.sqrt(1024))


def fit_cdan(Fs, ys, tr, va, Ft, tgt_idx, seed, max_epochs=200, patience=15):
    torch.manual_seed(seed)
    m = P.Readout().to(D)
    extra = CDANDisc(seed).to(D)
    opt = torch.optim.AdamW(list(m.parameters()) + list(extra.parameters()), lr=1e-3, weight_decay=1e-4)
    Xs_, Ys_ = torch.tensor(Fs, device=D), torch.tensor(ys, device=D)
    Xt_ = torch.tensor(Ft[tgt_idx], device=D)
    g = torch.Generator().manual_seed(seed)
    trt_, vat_ = torch.tensor(tr, device=D), torch.tensor(va, device=D)

    def logits(x):
        f = Fn.dropout(feats(m, x), 0.2, m.training)
        return f, m.B(f)

    best = (np.inf, None, 0); nb = int(np.ceil(len(tr) / 64)); step = 0
    for ep in range(max_epochs):
        m.train()
        for b in trt_[torch.randperm(len(tr), generator=g).to(D)].split(64):
            p_ = step / (nb * 50); a = 2 / (1 + np.exp(-10 * min(p_, 1))) - 1; step += 1
            fs, ls = logits(Xs_[b]); loss = Fn.cross_entropy(ls, Ys_[b])
            bt = torch.randint(len(Xt_), (len(b),), generator=g).to(D)
            ft, lt = logits(Xt_[bt])
            f = torch.cat([fs, ft]); pr = torch.softmax(torch.cat([ls, lt]), 1).detach()
            dlab = torch.cat([torch.ones(len(b)), torch.zeros(len(b))]).to(D)
            loss = loss + Fn.binary_cross_entropy_with_logits(extra(GRL.apply(f, a), pr).squeeze(1), dlab)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = Fn.cross_entropy(logits(Xs_[vat_])[1], Ys_[vat_]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
    m.load_state_dict(best[1]); m.eval()
    return m
