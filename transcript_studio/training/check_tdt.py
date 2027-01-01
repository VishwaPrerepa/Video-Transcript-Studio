import os, sys, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tdt_fast import TDTLossFast
from nemo.collections.asr.losses.rnnt_pytorch import TDTLossPytorch
torch.manual_seed(0)
B, T, U, V, durs = 2, 9, 4, 6, [0, 1, 2, 3, 4]
acts = torch.randn(B, T, U + 1, V + 1 + len(durs), dtype=torch.float64, requires_grad=True)
labels = torch.randint(0, V, (B, U)); al = torch.tensor([9, 7]); ll = torch.tensor([4, 3])
ref = TDTLossPytorch(blank=V, durations=durs, reduction="mean_batch", sigma=0.02)(acts=acts, labels=labels, act_lens=al, label_lens=ll)
g1, = torch.autograd.grad(ref, acts)
fast = TDTLossFast(V, durs, 0.02)(acts, labels, al, ll)
g2, = torch.autograd.grad(fast, acts)
print("loss", ref.item(), fast.item(), "max grad difference", (g1 - g2).abs().max().item())
