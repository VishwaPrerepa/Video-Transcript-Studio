"""TDT loss (Xu et al. 2023) on CPU: exact forward-backward in numba, same arcs as NeMo's TDTLossPytorch."""
import numpy as np, torch
from numba import njit

NEG = -np.inf

@njit(cache=True)
def lse(a, b):
    if a == NEG: return b
    if b == NEG: return a
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))

@njit(cache=True)
def one(lab, dur, labels, T, U, blank, durs, glab, gdur):
    # lab: (T, U+1, V) log-probs, dur: (T, U+1, D); states t in [0,T), u in [0,U]; terminal reached by blank to t == T at u == U.
    D = durs.shape[0]
    alpha = np.full((T, U + 1), NEG)
    alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U + 1):
            if t == 0 and u == 0: continue
            acc = NEG
            for n in range(D):
                l = durs[n]
                if t - l < 0: continue
                if l > 0 and alpha[t - l, u] != NEG:
                    acc = lse(acc, alpha[t - l, u] + lab[t - l, u, blank] + dur[t - l, u, n])
                if u > 0 and alpha[t - l, u - 1] != NEG:
                    acc = lse(acc, alpha[t - l, u - 1] + lab[t - l, u - 1, labels[u - 1]] + dur[t - l, u - 1, n])
            alpha[t, u] = acc
    beta = np.full((T, U + 1), NEG)
    for t in range(T - 1, -1, -1):
        for u in range(U, -1, -1):
            acc = NEG
            for n in range(D):
                l = durs[n]
                if l > 0:
                    if t + l == T and u == U:
                        acc = lse(acc, lab[t, u, blank] + dur[t, u, n])
                    elif t + l < T and beta[t + l, u] != NEG:
                        acc = lse(acc, lab[t, u, blank] + dur[t, u, n] + beta[t + l, u])
                if u < U and t + l < T and beta[t + l, u + 1] != NEG:
                    acc = lse(acc, lab[t, u, labels[u]] + dur[t, u, n] + beta[t + l, u + 1])
            beta[t, u] = acc
    logz = beta[0, 0]
    for t in range(T):
        for u in range(U + 1):
            a = alpha[t, u]
            if a == NEG: continue
            for n in range(D):
                l = durs[n]
                if l > 0:
                    nxt = NEG
                    if t + l == T and u == U: nxt = 0.0
                    elif t + l < T: nxt = beta[t + l, u]
                    if nxt != NEG:
                        g = np.exp(a + lab[t, u, blank] + dur[t, u, n] + nxt - logz)
                        glab[t, u, blank] -= g; gdur[t, u, n] -= g
                if u < U and t + l < T and beta[t + l, u + 1] != NEG:
                    g = np.exp(a + lab[t, u, labels[u]] + dur[t, u, n] + beta[t + l, u + 1] - logz)
                    glab[t, u, labels[u]] -= g; gdur[t, u, n] -= g
    return -logz

class _TDT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lab, dur, labels, act_lens, label_lens, blank, durs):
        L = lab.detach().double().numpy(); Dd = dur.detach().double().numpy()
        gl = np.zeros_like(L); gd = np.zeros_like(Dd); out = np.zeros(L.shape[0])
        for b in range(L.shape[0]):
            T, U = int(act_lens[b]), int(label_lens[b])
            out[b] = one(L[b, :T, :U + 1], Dd[b, :T, :U + 1], labels[b, :U].numpy().astype(np.int64), T, U, blank, durs,
                         gl[b, :T, :U + 1], gd[b, :T, :U + 1])
        ctx.save_for_backward(torch.from_numpy(gl).to(lab.dtype), torch.from_numpy(gd).to(dur.dtype))
        return torch.from_numpy(out).to(lab.dtype)
    @staticmethod
    def backward(ctx, grad):
        gl, gd = ctx.saved_tensors
        s = grad.view(-1, 1, 1, 1)
        return gl * s, gd * s, None, None, None, None, None

class TDTLossFast(torch.nn.Module):
    """Drop-in for NeMo's RNNTLoss(loss_name='tdt') on CPU: takes the joint's raw outputs, returns the mean over the batch."""
    def __init__(self, blank, durations, sigma=0.0):
        super().__init__(); self.blank, self.sigma = blank, sigma
        self.durs = np.array(durations, dtype=np.int64)
    def forward(self, log_probs, targets, input_lengths, target_lengths):
        D = len(self.durs)
        lab = torch.log_softmax(log_probs[..., :-D], -1) - self.sigma
        dur = torch.log_softmax(log_probs[..., -D:], -1)
        return _TDT.apply(lab, dur, targets.cpu(), input_lengths.cpu(), target_lengths.cpu(), self.blank, self.durs).mean()
