"""Hai mô hình học sâu 2024 chưa có bản đơn biến trong neuralforecast, viết lại theo mã gốc của tác giả
để chạy trong cùng khung huấn luyện của neuralforecast (cùng bộ chuẩn hóa, cùng cách lấy cửa sổ, cùng hàm mất mát).

  ModernTCN  Luo & Wang, ICLR 2024 (spotlight). Mã gốc: github.com/luodhhh/ModernTCN
             Nhánh CNN: chia cửa sổ lịch sử thành các đoạn (patch), rồi tích chập theo chiều sâu với nhân lớn trượt dọc trục
             thời gian, sau đó hai khối FFN tích chập 1x1. Một biến (M = 1) nên khối trộn giữa các biến (ConvFFN2) suy biến
             thành phép biến đổi theo từng kênh, giữ nguyên như mã gốc.
             Nhân lớn được viết ở dạng lúc huấn luyện của "structural re-parameterization": nhánh nhân lớn + nhánh nhân nhỏ
             cộng lại (mã gốc gộp hai nhánh thành một nhân khi suy luận; kết quả toán học như nhau).

  TimeXer    Wang và cộng sự, NeurIPS 2024. Mã gốc: github.com/thuml/TimeXer
             Nhánh Transformer, thiết kế cho đúng tình huống "một chuỗi mục tiêu + biến phụ":
             chuỗi mục tiêu cắt thành patch + một token toàn cục; self-attention giữa các patch và token toàn cục;
             mỗi biến phụ được nhúng cả chuỗi thành một token (kiểu iTransformer); chỉ token toàn cục nhìn sang biến phụ
             bằng cross-attention. neuralforecast chỉ có bản đa biến (mọi chuỗi trong một lô), không chạy được với
             15.000 chuỗi dài ngắn khác nhau, nên viết lại bản đơn biến.
             Khi không có biến phụ, mã gốc (chế độ 'S') dùng chính chuỗi mục tiêu làm token ngoại sinh; ở đây làm như vậy.

Cả hai không dùng RevIN của mã gốc: neuralforecast đã chuẩn hóa từng cửa sổ (scaler_type) trước khi đưa vào mô hình.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MAE


class _NFUnivariate(BaseModel):
    """Phần khai báo chung cho mô hình đơn biến, dự báo trực tiếp cả tầm h."""
    EXOGENOUS_FUTR = False
    EXOGENOUS_HIST = True
    EXOGENOUS_STAT = False
    MULTIVARIATE = False
    RECURRENT = False


# ---------------------------------------------------------------- ModernTCN
class _ModernTCNBlock(nn.Module):
    def __init__(self, d_model, large_size, small_size, ffn_ratio, dropout):
        super().__init__()
        self.dw_large = nn.Conv1d(d_model, d_model, large_size, padding=large_size // 2, groups=d_model, bias=False)
        self.dw_small = nn.Conv1d(d_model, d_model, small_size, padding=small_size // 2, groups=d_model, bias=False)
        self.bn_large, self.bn_small = nn.BatchNorm1d(d_model), nn.BatchNorm1d(d_model)
        self.norm = nn.BatchNorm1d(d_model)
        d_ff = d_model * ffn_ratio
        self.ffn1 = nn.Sequential(nn.Conv1d(d_model, d_ff, 1), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(d_ff, d_model, 1), nn.Dropout(dropout))
        # ConvFFN2 trộn giữa các biến (groups = d_model); với một biến nó là phép biến đổi riêng từng kênh
        self.ffn2 = nn.Sequential(nn.Conv1d(d_model, d_ff, 1, groups=d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Conv1d(d_ff, d_model, 1, groups=d_model), nn.Dropout(dropout))

    def forward(self, x):                                   # [B, D, N]
        z = self.bn_large(self.dw_large(x)) + self.bn_small(self.dw_small(x))
        z = self.norm(z)
        z = self.ffn1(z)
        z = self.ffn2(z)
        return x + z


class ModernTCN(_NFUnivariate):
    """ModernTCN (ICLR 2024), một biến. hist_exog (nếu có) được ghép thành kênh vào của lớp stem."""

    def __init__(self, h, input_size, patch_size=8, patch_stride=4, d_model=64, num_blocks=2, large_size=13, small_size=5,
                 ffn_ratio=2, dropout=0.2, head_dropout=0.1, hist_exog_list=None, loss=MAE(), valid_loss=None,
                 max_steps=1000, learning_rate=1e-3, num_lr_decays=-1, early_stop_patience_steps=-1, val_check_steps=100,
                 batch_size=32, valid_batch_size=None, windows_batch_size=1024, inference_windows_batch_size=1024,
                 start_padding_enabled=False, step_size=1, scaler_type="robust", random_seed=1, drop_last_loader=False,
                 alias=None, optimizer=None, optimizer_kwargs=None, lr_scheduler=None, lr_scheduler_kwargs=None,
                 dataloader_kwargs=None, **trainer_kwargs):
        super().__init__(h=h, input_size=input_size, hist_exog_list=hist_exog_list, loss=loss, valid_loss=valid_loss,
                         max_steps=max_steps, learning_rate=learning_rate, num_lr_decays=num_lr_decays,
                         early_stop_patience_steps=early_stop_patience_steps, val_check_steps=val_check_steps,
                         batch_size=batch_size, valid_batch_size=valid_batch_size, windows_batch_size=windows_batch_size,
                         inference_windows_batch_size=inference_windows_batch_size, start_padding_enabled=start_padding_enabled,
                         step_size=step_size, scaler_type=scaler_type, random_seed=random_seed, drop_last_loader=drop_last_loader,
                         alias=alias, optimizer=optimizer, optimizer_kwargs=optimizer_kwargs, lr_scheduler=lr_scheduler,
                         lr_scheduler_kwargs=lr_scheduler_kwargs, dataloader_kwargs=dataloader_kwargs, **trainer_kwargs)
        self.pad = patch_size - patch_stride
        n_patch = (input_size + self.pad - patch_size) // patch_stride + 1
        self.stem = nn.Conv1d(1 + self.hist_exog_size, d_model, patch_size, stride=patch_stride)
        self.blocks = nn.Sequential(*[_ModernTCNBlock(d_model, large_size, small_size, ffn_ratio, dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(head_dropout), nn.Linear(d_model * n_patch, h * self.loss.outputsize_multiplier))

    def forward(self, windows_batch):
        x = windows_batch["insample_y"]                         # [B, L, 1]
        if self.hist_exog_size > 0:
            x = torch.cat([x, windows_batch["hist_exog"]], dim=2)
        x = x.transpose(1, 2)                                   # [B, C, L]
        x = F.pad(x, (0, self.pad), mode="replicate")            # như mã gốc: đệm cuối chuỗi bằng giá trị cuối
        x = self.blocks(self.stem(x))                           # [B, D, N]
        return self.head(x).reshape(len(x), self.h, -1)


# ---------------------------------------------------------------- TimeXer
class _PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, n):
        return self.pe[:, :n]


class _TimeXerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ex):                               # x: [B, N+1, D] (token cuối là token toàn cục), ex: [B, C, D]
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, need_weights=False)[0]))
        glb = x[:, -1:, :]
        glb = self.norm2(glb + self.drop(self.cross_attn(glb, ex, ex, need_weights=False)[0]))
        x = torch.cat([x[:, :-1, :], glb], dim=1)
        return self.norm3(x + self.drop(self.ff(x)))


class TimeXer(_NFUnivariate):
    """TimeXer (NeurIPS 2024), một chuỗi mục tiêu; hist_exog là các biến phụ (ở đây: giá)."""

    def __init__(self, h, input_size, patch_len=4, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1,
                 hist_exog_list=None, loss=MAE(), valid_loss=None, max_steps=1000, learning_rate=1e-3, num_lr_decays=-1,
                 early_stop_patience_steps=-1, val_check_steps=100, batch_size=32, valid_batch_size=None,
                 windows_batch_size=1024, inference_windows_batch_size=1024, start_padding_enabled=False, step_size=1,
                 scaler_type="robust", random_seed=1, drop_last_loader=False, alias=None, optimizer=None, optimizer_kwargs=None,
                 lr_scheduler=None, lr_scheduler_kwargs=None, dataloader_kwargs=None, **trainer_kwargs):
        super().__init__(h=h, input_size=input_size, hist_exog_list=hist_exog_list, loss=loss, valid_loss=valid_loss,
                         max_steps=max_steps, learning_rate=learning_rate, num_lr_decays=num_lr_decays,
                         early_stop_patience_steps=early_stop_patience_steps, val_check_steps=val_check_steps,
                         batch_size=batch_size, valid_batch_size=valid_batch_size, windows_batch_size=windows_batch_size,
                         inference_windows_batch_size=inference_windows_batch_size, start_padding_enabled=start_padding_enabled,
                         step_size=step_size, scaler_type=scaler_type, random_seed=random_seed, drop_last_loader=drop_last_loader,
                         alias=alias, optimizer=optimizer, optimizer_kwargs=optimizer_kwargs, lr_scheduler=lr_scheduler,
                         lr_scheduler_kwargs=lr_scheduler_kwargs, dataloader_kwargs=dataloader_kwargs, **trainer_kwargs)
        assert input_size % patch_len == 0, "input_size phải chia hết cho patch_len (patch không chồng nhau như mã gốc)"
        self.patch_len, n_patch = patch_len, input_size // patch_len
        self.value_emb = nn.Linear(patch_len, d_model, bias=False)
        self.pos_emb = _PositionalEmbedding(d_model)
        self.glb_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.ex_emb = nn.Linear(input_size, d_model)            # nhúng "đảo" cả chuỗi biến phụ thành một token
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_TimeXerLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(dropout), nn.Linear(d_model * (n_patch + 1), h * self.loss.outputsize_multiplier))

    def forward(self, windows_batch):
        y = windows_batch["insample_y"][..., 0]                 # [B, L]
        B = len(y)
        p = y.unfold(-1, self.patch_len, self.patch_len)       # [B, N, patch_len]
        x = self.value_emb(p) + self.pos_emb(p.shape[1])
        x = self.drop(torch.cat([x, self.glb_token.expand(B, -1, -1)], dim=1))
        ex_series = windows_batch["hist_exog"].transpose(1, 2) if self.hist_exog_size > 0 else y.unsqueeze(1)   # [B, C, L]
        ex = self.drop(self.ex_emb(ex_series))
        for layer in self.layers:
            x = layer(x, ex)
        return self.head(self.norm(x)).reshape(B, self.h, -1)
