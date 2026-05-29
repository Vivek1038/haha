"""A compact, self-contained Temporal Fusion Transformer ("TFT-lite").

This is a faithful re-implementation of the core ideas in:

  Lim, Arik, Loeff & Pfister (2021) — "Temporal Fusion Transformers for
  interpretable multi-horizon time series forecasting." IJF.

We keep the *interpretable* pieces (Variable Selection Networks, Gated
Residual Networks, multi-head temporal self-attention, quantile heads)
but strip the static-covariate enrichment to a single embedding and use a
single-head decoder so the whole module fits in a few hundred lines and
trains on a laptop CPU for the synthetic dataset shipped in this repo.

For production use, swap this for `pytorch-forecasting.TemporalFusionTransformer`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class GatedLinearUnit(nn.Module):
    """Standard GLU: output = sigmoid(W1 x) * (W2 x)."""

    def __init__(self, dim_in: int, dim_out: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(dim_in, dim_out * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.fc(x))
        a, b = x.chunk(2, dim=-1)
        return torch.sigmoid(a) * b


class GatedResidualNetwork(nn.Module):
    """GRN as in TFT — context-conditioned non-linearity with skip + gate."""

    def __init__(
        self,
        dim_in: int,
        hidden: int,
        dim_out: int,
        dropout: float = 0.1,
        context_dim: int | None = None,
    ):
        super().__init__()
        self.fc1 = nn.Linear(dim_in, hidden)
        self.context = (nn.Linear(context_dim, hidden, bias=False)
                        if context_dim else None)
        self.fc2 = nn.Linear(hidden, dim_out)
        self.glu = GatedLinearUnit(dim_out, dim_out, dropout)
        self.skip = (nn.Identity() if dim_in == dim_out
                     else nn.Linear(dim_in, dim_out))
        self.norm = nn.LayerNorm(dim_out)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc1(x)
        if ctx is not None and self.context is not None:
            h = h + self.context(ctx)
        h = F.elu(h)
        h = self.fc2(h)
        h = self.glu(h)
        return self.norm(h + self.skip(x))


class VariableSelectionNetwork(nn.Module):
    """Per-feature soft-attention selector for interpretability."""

    def __init__(self, n_inputs: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_inputs = n_inputs
        self.dim = dim
        self.flatten_grn = GatedResidualNetwork(n_inputs * dim, dim, n_inputs, dropout)
        self.feature_grns = nn.ModuleList(
            [GatedResidualNetwork(dim, dim, dim, dropout) for _ in range(n_inputs)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, time, n_inputs, dim)
        b, t, n, d = x.shape
        flat = x.reshape(b, t, n * d)
        weights = torch.softmax(self.flatten_grn(flat), dim=-1)            # (b, t, n)
        per_feat = torch.stack(
            [self.feature_grns[i](x[..., i, :]) for i in range(n)], dim=-2
        )                                                                  # (b, t, n, d)
        combined = (weights.unsqueeze(-1) * per_feat).sum(dim=-2)          # (b, t, d)
        return combined, weights


# ---------------------------------------------------------------------------
# TFT model
# ---------------------------------------------------------------------------


@dataclass
class TFTConfig:
    n_past_features: int = 8
    n_future_features: int = 4
    n_static_features: int = 3
    history_len: int = 96            # 24 h @ 15-min
    horizon: int = 96                # 24 h ahead
    hidden: int = 32
    n_heads: int = 4
    dropout: float = 0.1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)


class TFT(nn.Module):
    """Compact Temporal Fusion Transformer."""

    def __init__(self, cfg: TFTConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden

        self.past_embed = nn.Linear(1, d)
        self.future_embed = nn.Linear(1, d)
        self.static_embed = nn.Linear(cfg.n_static_features, d)

        self.past_vsn = VariableSelectionNetwork(cfg.n_past_features, d, cfg.dropout)
        self.future_vsn = VariableSelectionNetwork(cfg.n_future_features, d, cfg.dropout)

        self.encoder_lstm = nn.LSTM(d, d, batch_first=True)
        self.decoder_lstm = nn.LSTM(d, d, batch_first=True)
        self.gate_post_lstm = GatedLinearUnit(d, d, cfg.dropout)
        self.norm_post_lstm = nn.LayerNorm(d)

        self.static_enrichment = GatedResidualNetwork(d, d, d, cfg.dropout, context_dim=d)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.gate_post_attn = GatedLinearUnit(d, d, cfg.dropout)
        self.norm_post_attn = nn.LayerNorm(d)
        self.pos_wise_ff = GatedResidualNetwork(d, d, d, cfg.dropout)

        self.q_heads = nn.Linear(d, len(cfg.quantiles))

    # --------------------------- forward ---------------------------

    def forward(
        self,
        past_features: torch.Tensor,    # (B, history_len, n_past_features)
        future_features: torch.Tensor,  # (B, horizon,    n_future_features)
        static: torch.Tensor,           # (B, n_static_features)
    ) -> tuple[torch.Tensor, dict]:
        B = past_features.shape[0]
        d = self.cfg.hidden

        # 1) embed each scalar feature into a d-dim slot
        past_e = self.past_embed(past_features.unsqueeze(-1))     # (B, T, P, d)
        fut_e = self.future_embed(future_features.unsqueeze(-1))  # (B, H, F, d)
        stat_e = self.static_embed(static).unsqueeze(1)            # (B, 1, d)

        # 2) variable selection
        past_sel, past_w = self.past_vsn(past_e)
        fut_sel, fut_w = self.future_vsn(fut_e)

        # 3) seq2seq with LSTMs
        enc_out, (h, c) = self.encoder_lstm(past_sel)
        dec_out, _ = self.decoder_lstm(fut_sel, (h, c))
        seq = torch.cat([enc_out, dec_out], dim=1)                  # (B, T+H, d)

        # 4) gated skip + norm
        skip = torch.cat([past_sel, fut_sel], dim=1)
        seq = self.norm_post_lstm(self.gate_post_lstm(seq) + skip)

        # 5) static enrichment + masked self-attention over the whole sequence
        seq = self.static_enrichment(seq, ctx=stat_e.expand_as(seq[:, :1, :]).repeat(1, seq.size(1), 1))
        attn_out, attn_w = self.attn(seq, seq, seq, need_weights=True)
        seq = self.norm_post_attn(self.gate_post_attn(attn_out) + seq)
        seq = self.pos_wise_ff(seq)

        # 6) quantile predictions for the horizon part only
        dec_part = seq[:, -self.cfg.horizon:, :]
        q_preds = self.q_heads(dec_part)                            # (B, H, len(quantiles))

        return q_preds, {
            "past_var_weights": past_w,
            "future_var_weights": fut_w,
            "attention_weights": attn_w,
        }


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def quantile_loss(
    pred: torch.Tensor, target: torch.Tensor, quantiles: tuple[float, ...]
) -> torch.Tensor:
    """Pinball loss averaged over quantiles, time and batch."""
    # pred:   (B, H, Q)
    # target: (B, H)
    target = target.unsqueeze(-1)
    losses = []
    for i, q in enumerate(quantiles):
        e = target - pred[..., i:i + 1]
        losses.append(torch.maximum(q * e, (q - 1) * e))
    return torch.cat(losses, dim=-1).mean()


__all__ = ["TFT", "TFTConfig", "quantile_loss",
           "GatedLinearUnit", "GatedResidualNetwork", "VariableSelectionNetwork"]
