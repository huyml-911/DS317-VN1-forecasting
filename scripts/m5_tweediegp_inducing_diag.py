"""Bounded diagnostic: step-1/step-2 behaviour of upstream TweedieGP on one M5 series
with all-T inducing points (stock CLI default) versus 200 inducing points (paper Appendix A).
Upstream modules are imported unmodified; the optimizer loop mirrors intermittentGP.fit.
Usage: python scripts/m5_tweediegp_inducing_diag.py <series_index> <num_inducing_points|all>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "TweedieGP" / "src"))
import gpytorch
from tweediegp.intermittent_gp import intermittentGP
from tweediegp import distributions

idx, m = int(sys.argv[1]), sys.argv[2]
m = None if m == "all" else int(m)
row = pd.read_csv(ROOT / "third_party/TweedieGP/data/M5/data.csv", skiprows=range(1, idx + 1), nrows=1)
y = torch.tensor(row.values[0], dtype=torch.float32)
h = 28
T = len(y) - h
x = torch.arange(len(y), dtype=torch.float32) / 365
train_x, train_y = x[:T], y[:T]
random_seed = 42
torch.manual_seed(random_seed)
model = intermittentGP("tweedie", None, "median-demand", 1.0, m, None, 50000)
model.build(train_x, train_y)
scale = torch.median(train_y[train_y != 0]).to(torch.float32)
train_y = train_y / scale
print(f"series {idx} T={T} inducing={'all' if m is None else m} scale={scale.item()} nonzero_frac={(train_y>0).float().mean().item():.3f}")

captured = {}
orig = distributions.Tweedie.log_prob
def spy(self, value):
    out = orig(self, value)
    captured.update(mu=self.mu.detach().clone(), lp=out.detach().clone(), value=value.detach().clone())
    return out
distributions.Tweedie.log_prob = spy

mll = gpytorch.mlls.VariationalELBO(model._likelihood, model._gp, num_data=T)
opt = torch.optim.Adam(mll.parameters(), lr=0.1)
for step in (1, 2, 3):
    model._gp.train(); model._likelihood.train(); mll.train()
    opt.zero_grad()
    try:
        pred = model._gp(train_x)
        loss = -mll(pred, train_y)
    except Exception as e:
        print(f"step {step}: exception {type(e).__name__}: {str(e)[:120]}")
        break
    kl = model._gp.variational_strategy.kl_divergence().item()
    mu, lp, val = captured["mu"], captured["lp"], captured["value"]
    print(f"step {step}: loss={loss.item():.6g} KL={kl:.6g} "
          f"pred_mean[min,max]=({pred.mean.min().item():.3g},{pred.mean.max().item():.3g}) "
          f"pred_std_max={pred.variance.clamp_min(0).sqrt().max().item():.3g} "
          f"quad mu min={mu.min().item():.3g} mu==0:{int((mu==0).sum())} "
          f"logprob -inf:{int(torch.isneginf(lp).sum())}/{lp.numel()} nan:{int(torch.isnan(lp).sum())}")
    if not torch.isfinite(loss):
        v = val.expand_as(lp)
        bad = torch.isneginf(lp)
        cause = (v > 0) & (mu == 0)
        print(f"  -inf entries={int(bad.sum())}; of these y>0 and softplus(f)==0: {int((bad & cause).sum())}; "
              f"y>0 and mu==0 total={int(cause.sum())}; -inf with mu>0: {int((bad & (mu > 0)).sum())}")
        break
    loss.backward()
    opt.step()
