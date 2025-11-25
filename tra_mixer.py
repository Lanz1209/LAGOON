from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TimeLagAttention", "TraMixer"]

# -----------------------------------------------------------------------------
# Time‑lag Attention
# -----------------------------------------------------------------------------
class TimeLagAttention(nn.Module):

    def __init__(self, feat_dim: int, num_lags: int = 3, *, normalize: bool = True,adaptive:bool = True) -> None:
        if num_lags < 0:
            raise ValueError("num_lags must be ≥ 0")
        super().__init__()
        self.num_lags = num_lags
        self.normalize = normalize
        self.adaptive = adaptive

        beta = torch.empty(feat_dim, num_lags + 1)

        if self.adaptive:

            nn.init.uniform_(beta, a=-0.05, b=0.05)
            self.beta = nn.Parameter(beta)
        else:

            with torch.no_grad():
                beta.fill_(1.0 / (num_lags + 1))

            self.register_buffer('beta', beta)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        if seq.ndim != 3:
            raise ValueError("Expected input of shape [B, C, T]")
        B, C, T = seq.shape
        p = self.num_lags

        beta = self.beta
        if self.normalize and self.adaptive:
            beta = torch.softmax(beta, dim=-1)

        weight = beta.unsqueeze(1)
        seq_pad = F.pad(seq, (p, 0), mode="replicate")
        out = F.conv1d(seq_pad, weight, groups=C)
        return out

# -----------------------------------------------------------------------------
# TraMixer
# -----------------------------------------------------------------------------
class TraMixer(nn.Module):

    def __init__(self, *, feat_dim: int | None = None, mix_ratio: float, num_lags: int, adaptive_weights: bool = True):
        super().__init__()
        if not (0.0 < mix_ratio < 1.0):
            raise ValueError("mix_ratio must be in (0, 1)")
        if num_lags < 0:
            raise ValueError("num_lags must be ≥ 0")

        self.mix_ratio = float(mix_ratio)
        self.num_lags = int(num_lags)
        self.adaptive_weights = adaptive_weights
        self._feat_dim_fixed = feat_dim is not None
        if self._feat_dim_fixed:
            self.tla: TimeLagAttention | None = TimeLagAttention(feat_dim, num_lags)
        else:
            self.tla = None

        self.post_mlp = nn.Identity()

    # ------------------------------------------------------------------
    def _lazy_build(self, C: int, device: torch.device) -> None:

        self.tla = TimeLagAttention(C, self.num_lags,adaptive=self.adaptive_weights).to(device)
        self._feat_dim_fixed = True

    # ------------------------------------------------------------------
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if src.shape != tgt.shape:
            raise ValueError("src and tgt must have identical shapes")
        if src.ndim != 3:
            raise ValueError("Expected tensors of shape [B, C, T]")

        B, C, T = src.shape
        if self.tla is None:
            self._lazy_build(C, src.device)
        elif C != self.tla.beta.shape[0]:
            raise ValueError(f"Channel mismatch: model was built for C={self.tla.beta.shape[0]}, but got C={C}")
        src_hat = self.tla(src)
        tgt_hat = self.tla(tgt)

        lam = self.mix_ratio
        src_aug = lam * src + (1.0 - lam) * tgt_hat
        tgt_aug = lam * tgt + (1.0 - lam) * src_hat

        return self.post_mlp(src_aug), self.post_mlp(tgt_aug)
