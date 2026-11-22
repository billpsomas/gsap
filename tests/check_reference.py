"""Compare gsap_loss.py with the training loss (src/open_clip/loss.py, SGAPLoss): values and gradients, on CPU.
Usage: PYTHONPATH=src python tests/check_reference.py"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gsap_loss import ranking_loss
from open_clip.loss import SGAPLoss

torch.manual_seed(0)
N, TAU = 96, 0.02
img = torch.nn.functional.normalize(torch.randn(N, 32), dim=-1)
txt = torch.nn.functional.normalize(img + 0.7 * torch.randn(N, 32), dim=-1)
CASES = [  # name, reference kwargs, training-loss kwargs
    ("gSAP",                     dict(scope="global", positives="include", agg="ap"),                 dict(agg="ap")),
    ("gSAP, -log",               dict(scope="global", positives="include", agg="log"),                dict(agg="logmean")),
    ("gSAP, Box-Cox gamma 0.5",  dict(scope="global", positives="include", agg="boxcox", gamma=0.5),  dict(agg="boxcox", gamma=0.5)),
    ("global PNP-Ds",            dict(scope="global", positives="exclude", agg="log"),                dict(agg="logmean", pos_mode="exclude")),
    ("global PNP-Dq, alpha 1",   dict(scope="global", positives="exclude", agg="ap"),                 dict(agg="ap", pos_mode="exclude")),
    ("global PNP-Dq, alpha 4",   dict(scope="global", positives="exclude", agg="pow", gamma=4.0),     dict(agg="pow", gamma=4.0, pos_mode="exclude")),
    ("mSAP",                     dict(scope="query", agg="ap"),                                       dict(agg="ap", scope="query")),
    ("PNP-Ds",                   dict(scope="query", agg="log"),                                      dict(agg="logmean", scope="query")),
    ("PNP-Dq, alpha 4",          dict(scope="query", agg="pow", gamma=4.0),                           dict(agg="pow", gamma=4.0, scope="query")),
]
ok = True
for name, ref_kw, trn_kw in CASES:
    S1 = (img @ txt.t()).requires_grad_(True); l1 = ranking_loss(S1, tau=TAU, **ref_kw); (g1,) = torch.autograd.grad(l1, S1)
    fn = SGAPLoss(tau=TAU, rank=0, world_size=1, drop=0.0, chunk=0, scale_mode="raw", kernel="sigmoid", **trn_kw)
    S2 = (img @ txt.t()).requires_grad_(True); pos = torch.arange(N)
    l2 = fn._sgap_per_query_sym(S2, S2.t(), pos) if trn_kw.get("scope") == "query" else fn._sgap_flatten_global_one_positive(S2, pos)
    (g2,) = torch.autograd.grad(l2, S2)
    dl = abs(float(l1) - float(l2)); dg = float((g1 - g2).norm() / g2.norm().clamp_min(1e-30))
    good = dl < 1e-5 and dg < 1e-4; ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {name:26s} loss {float(l1):.6f} vs {float(l2):.6f}   |d loss| {dl:.1e}   rel d grad {dg:.1e}")
print("ALL OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
