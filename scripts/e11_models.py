"""E11 model definitions: extended ModernTCN and TimeXer (static and calendar inputs, positive head), a Poisson deviance loss,
a softplus LSTM wrapper and a final-state direct LSTM. Pre-registration: reports/2026-11-30_dl_v2_gpu_rerun.md.

The original classes in hoc_sau_mo_hinh.py stay untouched and are used for the control rung R0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralforecast.losses.pytorch import BasePointLoss, _weighted_mean
from neuralforecast.models import LSTM

from hoc_sau_mo_hinh import ModernTCN, TimeXer

INIT_BIAS = 0.5413   # softplus(0.5413) = 1, so the start forecast equals the series level


class PoissonDeviance(BasePointLoss):
    """Mean Poisson deviance 2 (y log(y / mu) - (y - mu)) with weights, the objective of the GBM poisson loss."""

    def __init__(self, horizon_weight=None):
        super().__init__(horizon_weight=horizon_weight, outputsize_multiplier=1, output_names=[""])

    def __call__(self, y, y_hat, mask=None, y_insample=None):
        mu = y_hat.clamp_min(1e-6)
        y = y.clamp_min(0.0)
        dev = 2.0 * (y * (torch.log(y.clamp_min(1e-8)) - torch.log(mu)) - y + mu)    # y log y = 0 at y = 0, finite gradient
        return _weighted_mean(losses=dev, weights=self._compute_weights(y=y, mask=mask))


class _Ext:
    """Shared helpers: concatenate static and future covariates to the encoder summary, optional softplus link."""

    def _setup_ext(self, positive):
        self.positive = positive
        self.extra_dim = self.stat_exog_size + self.h * self.futr_exog_size

    def _extras(self, z, wb):
        parts = [z]
        if self.stat_exog_size > 0:
            parts.append(wb["stat_exog"])
        if self.futr_exog_size > 0:
            parts.append(wb["futr_exog"][:, -self.h:].flatten(1))
        return torch.cat(parts, dim=1)

    def _link(self, out):
        return F.softplus(out) if self.positive else out


class ModernTCNX(_Ext, ModernTCN):
    EXOGENOUS_FUTR = True
    EXOGENOUS_STAT = True
    EXOGENOUS_CAT = True

    def __init__(self, *args, positive=True, head_dropout=0.1, **kw):
        super().__init__(*args, head_dropout=head_dropout, **kw)
        self._setup_ext(positive)
        d_in = self.head[2].in_features
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(d_in + self.extra_dim, self.h * self.loss.outputsize_multiplier))
        if positive:
            nn.init.constant_(self.head[1].bias, INIT_BIAS)

    def forward(self, wb):
        x = wb["insample_y"].transpose(1, 2)
        x = F.pad(x, (0, self.pad), mode="replicate")
        z = self.blocks(self.stem(x)).flatten(1)
        return self._link(self.head(self._extras(z, wb)).reshape(len(z), self.h, -1))


class TimeXerX(_Ext, TimeXer):
    EXOGENOUS_FUTR = True
    EXOGENOUS_STAT = True
    EXOGENOUS_CAT = True

    def __init__(self, *args, positive=True, dropout=0.1, **kw):
        super().__init__(*args, dropout=dropout, **kw)
        self._setup_ext(positive)
        d_in = self.head[2].in_features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in + self.extra_dim, self.h * self.loss.outputsize_multiplier))
        if positive:
            nn.init.constant_(self.head[1].bias, INIT_BIAS)

    def forward(self, wb):
        y = wb["insample_y"][..., 0]
        B = len(y)
        p = y.unfold(-1, self.patch_len, self.patch_len)
        x = self.value_emb(p) + self.pos_emb(p.shape[1])
        x = self.drop(torch.cat([x, self.glb_token.expand(B, -1, -1)], dim=1))
        ex = self.drop(self.ex_emb(y.unsqueeze(1)))
        for layer in self.layers:
            x = layer(x, ex)
        z = self.norm(x).flatten(1)
        return self._link(self.head(self._extras(z, wb)).reshape(B, self.h, -1))


class LSTMFinal(ModernTCNX):
    """Direct LSTM: last hidden state of a 2 layer LSTM goes through an MLP that emits all 13 values at once."""

    def __init__(self, *args, hidden=128, dropout=0.1, **kw):
        super().__init__(*args, **kw)
        del self.stem, self.blocks
        self.rnn = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, self.h * self.loss.outputsize_multiplier))
        nn.init.constant_(self.head[3].bias, INIT_BIAS)

    def forward(self, wb):
        out, _ = self.rnn(wb["insample_y"])
        return self._link(self.head(out[:, -1]).reshape(len(out), self.h, -1))


class LSTMPos(LSTM):
    """Stock neuralforecast LSTM (direct or recurrent) with a softplus on every output, so the Poisson mean is positive."""

    def forward(self, windows_batch):
        return F.softplus(super().forward(windows_batch))
