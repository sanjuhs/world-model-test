"""Matched Transformer architectures for testing non-negative & completely positive constraints
with LayerSkip-style progressive layer dropout and per-layer early-exit supervision.

Four controlled variants:
1. baseline            : Standard unconstrained Pre-RMSNorm Transformer with ReLU MLP.
2. strictly_positive   : All weights >= 0 (PGD-clamped), RMSNorm gamma >= 0, non-negative
                         positional embeddings, and thresholded ReLU(xW^T - tau) (tau >= 0)
                         so all activations stay >= 0 without collapsing to a linear map.
3. semi_nonnegative    : Signed embeddings/attention (preserving inhibition & routing) +
                         strictly non-negative sparse MLP activations (h >= 0, L1 penalty)
                         and non-negative additive MLP output weights (W_down >= 0).
4. completely_positive : CP-operator-factorized Transformer blocks (M = B B^T, B >= 0):
                         QK similarity kernel B_qk B_qk^T, VO operator B_vo B_vo^T, and
                         symmetric thresholded CP MLP ReLU(x B - tau) B^T whose active-support
                         local Jacobian B_S B_S^T lies strictly in the completely positive cone CP_d.
                         (Note: overall nonlinear block with softmax + RMSNorm is CP-operator-factorized,
                         not a linear CP map.)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


VariantName = Literal[
    "baseline",
    "strictly_positive",
    "semi_nonnegative",
    "completely_positive",
]


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    max_seq_len: int = 128
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    d_ff: int = 512
    cp_rank: int = 256
    variant: VariantName = "baseline"
    layer_dropout_max: float = 0.2
    l1_mlp_coef: float = 1e-4
    dropout: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


def _init_nonneg_(tensor: torch.Tensor, fan_in: int, scale: float = 1.0, sparsity: float = 0.35) -> None:
    """Initialize a non-negative weight matrix with calibrated O(1) forward activation scale.

    When x >= 0 and W >= 0, E[x @ W^T] scales as O(fan_in * E[W]) rather than O(sqrt(fan_in)).
    Using sparse positive init with E[W] ~ scale / fan_in preserves variance and avoids
    uniform positive averaging collapse.
    """
    with torch.no_grad():
        mean_val = scale / max(1, fan_in)
        tensor.uniform_(0.0, 2.0 * mean_val)
        if sparsity > 0.0:
            mask = (torch.rand_like(tensor) > sparsity).to(tensor.dtype)
            tensor.mul_(mask / max(1e-6, 1.0 - sparsity))


class RMSNorm(nn.Module):
    """RMSNorm preserves non-negativity: if x >= 0 and weight >= 0, output is strictly >= 0."""

    def __init__(self, dim: int, eps: float = 1e-6, non_negative: bool = False):
        super().__init__()
        self.eps = eps
        self.non_negative = non_negative
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.non_negative:
            self.weight.data.clamp_(min=0.05)


class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention supporting baseline, strictly_positive,
    semi_nonnegative, and completely_positive (CP-factorized QK & VO operators).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.variant = cfg.variant

        if self.variant == "completely_positive":
            # Symmetric CP kernel per head: (X B_h)(X B_h)^T = X (B_h B_h^T) X^T with B_h >= 0
            # and CP value-output operator: M_vo = B_vo B_vo^T with B_vo >= 0.
            self.qk_factor = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.vo_factor = nn.Parameter(torch.empty(cfg.d_model, cfg.cp_rank))
            _init_nonneg_(self.qk_factor.weight, cfg.d_model, scale=1.2, sparsity=0.4)
            # For out = (x @ B_vo) @ B_vo^T: E[out] ~ d_model * cp_rank * E[B_vo]^2
            _init_nonneg_(
                self.vo_factor,
                max(1, int(math.sqrt(cfg.d_model * cfg.cp_rank))),
                scale=0.9,
                sparsity=0.4,
            )
        else:
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            if self.variant == "strictly_positive":
                for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                    _init_nonneg_(proj.weight, cfg.d_model, scale=1.1, sparsity=0.4)
            else:
                for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)

        self.attn_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )

        if self.variant == "completely_positive":
            qk = self.qk_factor(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(qk, qk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn_drop = self.attn_dropout(attn)

            v = x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            mixed = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            out = torch.matmul(torch.matmul(mixed, self.vo_factor), self.vo_factor.transpose(0, 1))
            return out, attn

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn_drop = self.attn_dropout(attn)

        mixed = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(mixed), attn

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.variant == "strictly_positive":
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                proj.weight.data.clamp_(min=0.0)
        elif self.variant == "completely_positive":
            self.qk_factor.weight.data.clamp_(min=0.0)
            self.vo_factor.data.clamp_(min=0.0)


class ConstrainedMLP(nn.Module):
    """MLP supporting all 4 constraint regimes plus exact neuron ablation masks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.variant

        if self.variant == "completely_positive":
            # Symmetric thresholded CP operator:
            #   h = ReLU(x @ B - tau) >= 0,  out = h @ B^T
            # On any active ReLU support S, the local Jacobian is B_S B_S^T in CP_d.
            # Scale E[B] ~ 1 / sqrt(d_model * d_ff * 0.4) so out stays O(1) across any d_ff/d_model ratio.
            self.B = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))
            eff_fan = max(1, int(math.sqrt(cfg.d_model * cfg.d_ff * 0.45)))
            _init_nonneg_(self.B, eff_fan, scale=1.0, sparsity=0.45)
            # Calibrate threshold tau to match expected pre-activation x @ B (~ d_model * E[B])
            expected_pre = cfg.d_model * (1.0 / eff_fan)
            self.tau = nn.Parameter(torch.empty(cfg.d_ff).uniform_(0.45 * expected_pre, 0.95 * expected_pre))
        elif self.variant == "strictly_positive":
            # Thresholded non-negative MLP:
            #   h = ReLU(x @ W_up^T - tau) >= 0,  out = h @ W_down^T >= 0
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            _init_nonneg_(self.up_proj.weight, cfg.d_model, scale=1.1, sparsity=0.45)
            _init_nonneg_(self.down_proj.weight, cfg.d_ff, scale=1.2, sparsity=0.45)
            self.tau = nn.Parameter(torch.empty(cfg.d_ff).uniform_(0.45, 0.95))
        elif self.variant == "semi_nonnegative":
            # Signed feature detector W_up + strictly non-negative sparse h >= 0 + non-negative write-out W_down >= 0
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.up_proj.bias)
            _init_nonneg_(self.down_proj.weight, cfg.d_ff, scale=0.8, sparsity=0.3)
        else:
            # Standard unconstrained ReLU baseline
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.up_proj.bias)
            nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        ablation_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.variant == "completely_positive":
            h = F.relu(torch.matmul(x, self.B) - self.tau)
            if ablation_mask is not None:
                h = h * ablation_mask
            out = torch.matmul(h, self.B.transpose(0, 1))
            return out, h

        if self.variant == "strictly_positive":
            h = F.relu(self.up_proj(x) - self.tau)
            if ablation_mask is not None:
                h = h * ablation_mask
            out = self.down_proj(h)
            return out, h

        h = F.relu(self.up_proj(x))
        if ablation_mask is not None:
            h = h * ablation_mask
        out = self.down_proj(h)
        return out, h

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.variant == "strictly_positive":
            self.up_proj.weight.data.clamp_(min=0.0)
            self.down_proj.weight.data.clamp_(min=0.0)
            self.tau.data.clamp_(min=0.0)
        elif self.variant == "semi_nonnegative":
            self.down_proj.weight.data.clamp_(min=0.0)
        elif self.variant == "completely_positive":
            self.B.data.clamp_(min=0.0)
            self.tau.data.clamp_(min=0.0)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.non_negative_stream = cfg.variant in ("strictly_positive", "completely_positive")
        self.norm1 = RMSNorm(cfg.d_model, non_negative=self.non_negative_stream)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, non_negative=self.non_negative_stream)
        self.mlp = ConstrainedMLP(cfg)
        init_scale = 1.0 / math.sqrt(max(1, cfg.n_layers))
        self.attn_scale = nn.Parameter(torch.tensor(init_scale))
        self.mlp_scale = nn.Parameter(torch.tensor(init_scale))

    def forward(
        self,
        x: torch.Tensor,
        ablation_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, attn_probs = self.attn(self.norm1(x))
        x = x + self.attn_scale * attn_out
        mlp_out, mlp_act = self.mlp(self.norm2(x), ablation_mask=ablation_mask)
        x = x + self.mlp_scale * mlp_out
        return x, mlp_act, attn_probs

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        self.norm1.enforce_constraints()
        self.norm2.enforce_constraints()
        self.attn.enforce_constraints()
        self.mlp.enforce_constraints()
        if self.non_negative_stream:
            self.attn_scale.data.clamp_(min=0.0)
            self.mlp_scale.data.clamp_(min=0.0)


class ConstrainedEarlyExitTransformer(nn.Module):
    """Causal Transformer with LayerSkip progressive layer dropout and early-exit readout."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.non_negative_stream = cfg.variant in ("strictly_positive", "completely_positive")

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)

        if self.non_negative_stream:
            _init_nonneg_(self.tok_emb.weight, 1, scale=0.8, sparsity=0.45)
            _init_nonneg_(self.pos_emb.weight, 1, scale=0.25, sparsity=0.45)
        else:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, non_negative=self.non_negative_stream)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if self.non_negative_stream:
            _init_nonneg_(self.lm_head.weight, cfg.d_model, scale=2.0, sparsity=0.2)
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.enforce_constraints()

    def project_to_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.logit_scale * self.lm_head(self.final_norm(hidden))

    def forward(
        self,
        input_ids: torch.Tensor,
        exit_layer: Optional[int] = None,
        return_all_exits: bool = False,
        return_mlp_acts: bool = False,
        return_attn_probs: bool = False,
        apply_layer_dropout: bool = False,
        ablation_masks: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            input_ids = input_ids[:, -self.cfg.max_seq_len :]
            seq_len = self.cfg.max_seq_len

        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        target_layers = self.cfg.n_layers if exit_layer is None else max(1, min(exit_layer, self.cfg.n_layers))

        all_hidden: List[torch.Tensor] = []
        all_mlp_acts: List[torch.Tensor] = []
        all_attn_probs: List[torch.Tensor] = []
        executed_layers: List[bool] = []

        for idx in range(target_layers):
            block = self.blocks[idx]
            # LayerSkip progressive layer dropout: preserve layer 0 AND final layer (n_layers - 1);
            # drop intermediate layers progressively more often with depth.
            drop_this_layer = False
            if (
                apply_layer_dropout
                and self.training
                and 0 < idx < (self.cfg.n_layers - 1)
                and self.cfg.layer_dropout_max > 0
            ):
                p_drop = self.cfg.layer_dropout_max * (idx / max(1, self.cfg.n_layers - 2))
                if torch.rand((), device=x.device).item() < p_drop:
                    drop_this_layer = True

            mask = None if ablation_masks is None else ablation_masks.get(idx)
            if drop_this_layer:
                executed_layers.append(False)
                mlp_act = None
                attn_probs = None
            else:
                executed_layers.append(True)
                x, mlp_act, attn_probs = block(x, ablation_mask=mask)

            if return_all_exits:
                all_hidden.append(x)
            if return_mlp_acts:
                if mlp_act is None:
                    mlp_act = torch.zeros(bsz, seq_len, self.cfg.d_ff, device=x.device, dtype=x.dtype)
                all_mlp_acts.append(mlp_act)
            if return_attn_probs and attn_probs is not None:
                all_attn_probs.append(attn_probs)

        out: Dict[str, object] = {
            "last_hidden": x,
            "executed_layers": executed_layers,
        }
        if return_all_exits:
            # Project only once per layer and reuse final exit for `logits` (avoiding redundant projection)
            all_logits: List[Optional[torch.Tensor]] = []
            last_logits: Optional[torch.Tensor] = None
            for h, was_exec in zip(all_hidden, executed_layers):
                if was_exec or last_logits is None:
                    last_logits = self.project_to_logits(h)
                all_logits.append(last_logits)
            out["all_logits"] = all_logits
            out["all_hidden"] = all_hidden
            out["logits"] = last_logits
        else:
            out["logits"] = self.project_to_logits(x)

        if return_mlp_acts:
            out["mlp_acts"] = all_mlp_acts
        if return_attn_probs:
            out["attn_probs"] = all_attn_probs
        return out

    def compute_layerskip_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        apply_layer_dropout: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Weighted multi-exit CE loss renormalized strictly over executed layers (no duplicate exits)."""
        out = self.forward(
            input_ids,
            return_all_exits=True,
            return_mlp_acts=(self.cfg.variant == "semi_nonnegative"),
            apply_layer_dropout=apply_layer_dropout,
        )
        all_logits: List[torch.Tensor] = out["all_logits"]  # type: ignore[assignment]
        executed_layers: List[bool] = out["executed_layers"]  # type: ignore[assignment]
        n_layers = len(all_logits)

        raw_weights = [float(i + 1) for i in range(n_layers)]
        raw_weights[-1] *= 2.0

        # Renormalize strictly over executed layers so dropped layers do not duplicate preceding CE loss
        exec_weight_sum = sum(w for w, ex in zip(raw_weights, executed_layers) if ex)
        flat_targets = targets.reshape(-1)

        per_layer_losses: List[Optional[float]] = []
        total_loss = torch.zeros((), device=input_ids.device)
        last_ce_val = 0.0
        final_layer_ce: Optional[float] = None

        for l_idx, (w, logits, ex) in enumerate(zip(raw_weights, all_logits, executed_layers)):
            if not ex:
                per_layer_losses.append(None)
                continue
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), flat_targets)
            total_loss = total_loss + (w / max(1e-8, exec_weight_sum)) * ce
            last_ce_val = float(ce.detach().item())
            per_layer_losses.append(last_ce_val)
            if l_idx == n_layers - 1:
                final_layer_ce = last_ce_val

        l1_val = 0.0
        if self.cfg.variant == "semi_nonnegative" and self.cfg.l1_mlp_coef > 0:
            mlp_acts: List[torch.Tensor] = out["mlp_acts"]  # type: ignore[assignment]
            exec_acts = [a for a, ex in zip(mlp_acts, executed_layers) if ex]
            if exec_acts:
                l1_penalty = sum(act.abs().mean() for act in exec_acts) / len(exec_acts)
                total_loss = total_loss + self.cfg.l1_mlp_coef * l1_penalty
                l1_val = float(l1_penalty.detach().item())

        actual_max_depth = max((i + 1 for i, ex in enumerate(executed_layers) if ex), default=0)
        return total_loss, {
            "total_loss": float(total_loss.detach().item()),
            "final_layer_executed": bool(executed_layers[-1]),
            "actual_max_executed_depth": actual_max_depth,
            "final_layer_loss": final_layer_ce,
            "last_executed_loss": last_ce_val,
            "layer1_loss": per_layer_losses[0] if per_layer_losses[0] is not None else last_ce_val,
            "per_layer_losses": per_layer_losses,
            "mlp_l1": l1_val,
        }

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.non_negative_stream:
            self.tok_emb.weight.data.clamp_(min=0.0)
            self.pos_emb.weight.data.clamp_(min=0.0)
            self.lm_head.weight.data.clamp_(min=0.0)
            self.logit_scale.data.clamp_(min=0.1)
        self.final_norm.enforce_constraints()
        for block in self.blocks:
            block.enforce_constraints()

    @torch.no_grad()
    def verify_constraints(self, sample_input_ids: torch.Tensor) -> Dict[str, object]:
        """Empirically verify finiteness, positivity, CP factor invariants across EVERY layer,
        and forward representation health (firing rate, token cosine similarity, attention entropy).
        """
        was_training = self.training
        self.eval()
        out = self.forward(
            sample_input_ids,
            return_all_exits=True,
            return_mlp_acts=True,
            return_attn_probs=True,
            apply_layer_dropout=False,
        )
        all_hidden: List[torch.Tensor] = out["all_hidden"]  # type: ignore[assignment]
        mlp_acts: List[torch.Tensor] = out["mlp_acts"]  # type: ignore[assignment]
        attn_probs: List[torch.Tensor] = out["attn_probs"]  # type: ignore[assignment]

        constrained_tensors: List[torch.Tensor] = []
        if self.cfg.variant in ("strictly_positive", "completely_positive"):
            for p in self.parameters():
                constrained_tensors.append(p.detach().reshape(-1))
        elif self.cfg.variant == "semi_nonnegative":
            for blk in self.blocks:
                constrained_tensors.append(blk.mlp.down_proj.weight.detach().reshape(-1))
        else:
            for p in self.parameters():
                constrained_tensors.append(p.detach().reshape(-1))

        all_params_flat = torch.cat([p.detach().reshape(-1) for p in self.parameters()])
        all_w = torch.cat(constrained_tensors)
        all_h = torch.cat([h.detach().reshape(-1) for h in all_hidden])
        all_a = torch.cat([a.detach().reshape(-1) for a in mlp_acts])
        all_exit_logits: List[torch.Tensor] = out["all_logits"]  # type: ignore[assignment]
        all_logits_flat = torch.cat([lg.detach().reshape(-1) for lg in all_exit_logits])

        # Check finiteness across EVERY parameter, EVERY exit's logits, residual states, and MLP acts!
        weights_finite = bool(torch.isfinite(all_params_flat).all().item())
        acts_finite = bool(
            torch.isfinite(all_h).all().item()
            and torch.isfinite(all_a).all().item()
            and torch.isfinite(all_logits_flat).all().item()
        )
        nonfinite_param_count = int((~torch.isfinite(all_params_flat)).sum().item())
        nonfinite_act_count = int(
            (~torch.isfinite(all_h)).sum().item()
            + (~torch.isfinite(all_a)).sum().item()
            + (~torch.isfinite(all_logits_flat)).sum().item()
        )
        if not (weights_finite and acts_finite):
            raise FloatingPointError(
                f"[{self.cfg.variant}] Non-finite values detected: "
                f"params={nonfinite_param_count}, acts_or_logits={nonfinite_act_count}"
            )

        # Forward health diagnostics to detect positive averaging collapse
        final_h = all_hidden[-1].detach().float()  # (B, T, d)
        normed_h = F.normalize(final_h, dim=-1)
        # Mean off-diagonal pairwise token cosine similarity within each sequence
        cos_mats = torch.matmul(normed_h, normed_h.transpose(-2, -1))
        seq_t = cos_mats.size(-1)
        if seq_t > 1:
            eye = torch.eye(seq_t, device=cos_mats.device, dtype=torch.bool).unsqueeze(0)
            mean_tok_cos = float(cos_mats.masked_select(~eye).mean().item())
        else:
            mean_tok_cos = 1.0

        # Attention entropy averaged across layers/heads/tokens
        entropies = []
        for ap in attn_probs:
            p = ap.detach().float().clamp(min=1e-9)
            entropies.append(float((-(p * p.log()).sum(dim=-1)).mean().item()))

        residual_rms = [float(h.detach().float().pow(2).mean().sqrt().item()) for h in all_hidden]
        mlp_firing_rate = float((all_a > 1e-6).float().mean().item())

        report: Dict[str, object] = {
            "param_count": int(sum(p.numel() for p in self.parameters())),
            "all_weights_finite": weights_finite,
            "all_acts_finite": acts_finite,
            "min_constrained_weight": float(all_w.min().item()),
            "frac_negative_constrained_weights": float((all_w < -1e-7).float().mean().item()),
            "weight_zero_sparsity": float((all_w.abs() < 1e-7).float().mean().item()),
            "min_residual_act": float(all_h.min().item()),
            "frac_negative_residual_acts": float((all_h < -1e-7).float().mean().item()),
            "min_mlp_act": float(all_a.min().item()),
            "frac_negative_mlp_acts": float((all_a < -1e-7).float().mean().item()),
            "mlp_zero_sparsity": float((all_a.abs() < 1e-7).float().mean().item()),
            "mlp_firing_rate": mlp_firing_rate,
            "final_token_cosine_sim": mean_tok_cos,
            "mean_attn_entropy": float(sum(entropies) / max(1, len(entropies))),
            "residual_rms_by_layer": residual_rms,
        }

        if self.cfg.variant == "completely_positive":
            # Exhaustively verify CP factorization across EVERY layer:
            # A matrix M = B B^T is completely positive by construction iff factor B >= 0 (entrywise).
            # We verify min(B) >= 0 across every layer's QK, VO, and MLP factors, plus check active
            # MLP support B_S B_S^T symmetry & PSD bounds as sanity diagnostics.
            min_qk_factor = min(float(blk.attn.qk_factor.weight.min().item()) for blk in self.blocks)
            min_vo_factor = min(float(blk.attn.vo_factor.min().item()) for blk in self.blocks)
            min_mlp_factor = min(float(blk.mlp.B.min().item()) for blk in self.blocks)

            worst_sym_err = 0.0
            worst_min_eig = float("inf")
            for l_idx, blk in enumerate(self.blocks):
                B = blk.mlp.B.detach().float()
                active_cols = (mlp_acts[l_idx] > 0).any(dim=(0, 1))
                B_active = B[:, active_cols] if active_cols.any() else B[:, :1]
                M_active = B_active @ B_active.transpose(0, 1)
                worst_sym_err = max(worst_sym_err, float((M_active - M_active.T).abs().max().item()))
                worst_min_eig = min(worst_min_eig, float(torch.linalg.eigvalsh(M_active).min().item()))

            report["cp_all_factors_nonneg"] = bool(
                min_qk_factor >= -1e-7 and min_vo_factor >= -1e-7 and min_mlp_factor >= -1e-7
            )
            report["cp_min_qk_factor"] = min_qk_factor
            report["cp_min_vo_factor"] = min_vo_factor
            report["cp_min_mlp_factor"] = min_mlp_factor
            report["cp_active_mlp_worst_sym_err"] = worst_sym_err
            report["cp_active_mlp_worst_min_eig"] = worst_min_eig

        if was_training:
            self.train()
        return report

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 24,
        exit_layer: Optional[int] = None,
        temperature: float = 0.0,
        ablation_masks: Optional[Dict[int, torch.Tensor]] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy (temperature=0) or sampled generation exiting early at `exit_layer`.

        Stops emitting new tokens once every sequence in the batch has generated `eos_token_id`
        (freezes finished rows on `eos_token_id` so post-EOS tokens never pollute decoding).
        """
        was_training = self.training
        self.eval()
        idx = input_ids.clone()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.max_seq_len :]
            logits = self.forward(
                ctx,
                exit_layer=exit_layer,
                apply_layer_dropout=False,
                ablation_masks=ablation_masks,
            )["logits"]
            next_logits = logits[:, -1, :]
            if not torch.isfinite(next_logits).all():
                raise FloatingPointError(f"[{self.cfg.variant}] Non-finite logits during generate(exit_layer={exit_layer})")
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None:
                next_tok = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_tok, eos_token_id),
                    next_tok,
                )
                finished = finished | (next_tok.squeeze(1) == eos_token_id)
            idx = torch.cat([idx, next_tok], dim=1)
            if eos_token_id is not None and finished.all():
                break
        if was_training:
            self.train()
        return idx
