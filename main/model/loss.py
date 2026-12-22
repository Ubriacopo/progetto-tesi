import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.functional import logsigmoid

from main.utils.logging import make_logger


def normalize_embeddings(x: Tensor) -> Tensor:
    epsilon = 1e-12
    if x.dtype in (torch.float16, torch.bfloat16):
        epsilon = torch.finfo(x.dtype).eps
        x = x.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    # Keep zero-vector gradients finite even when earlier layers used float16.
    return x / norm.masked_fill(norm == 0, 1).clamp_min(epsilon)


@torch.no_grad()
def siglip_random_baseline(loss_fn, a, b):
    # shuffle targets to break alignment
    idx = torch.randperm(b.shape[0], device=b.device)
    return loss_fn(a, b[idx])


class SiglipLoss(nn.Module):
    def __init__(
            self,
            init_tau=0.07,
            init_bias=-10,
            tau_min: float = 0.01,
            tau_max: float = 0.5,
            bias_scale: float = 5.0,
            stop_grad_target: bool = False,
    ):
        super(SiglipLoss, self).__init__()
        self.stop_grad_target: bool = stop_grad_target
        self.logger = make_logger(self.__class__.__name__)
        if self.stop_grad_target:
            self.logger.info("Heads will be detached for forward pass in this class instance")

        self.LOGT_MIN = math.log(1 / tau_max)
        self.LOGT_MAX = math.log(1 / tau_min)

        self.bias_scale = float(bias_scale)

        init_logt = math.log(1.0 / float(init_tau))
        p = (init_logt - self.LOGT_MIN) / (self.LOGT_MAX - self.LOGT_MIN)
        p = min(max(p, 1e-4), 1.0 - 1e-4)  # keep invertible
        init_u = math.log(p / (1.0 - p))
        self.logt = nn.Parameter(torch.tensor([init_u], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor([init_bias], dtype=torch.float32))

    def logit_scale(self) -> torch.Tensor:
        return (self.LOGT_MIN + (self.LOGT_MAX - self.LOGT_MIN) * torch.sigmoid(self.logt)).exp()

    def effective_bias(self) -> torch.Tensor:
        return self.bias_scale * torch.tanh(self.bias / self.bias_scale)

    def forward(self, za: torch.Tensor, zb: torch.Tensor, zb_negative: Optional[torch.Tensor] = None, ignore_mask=None):
        """
        How does siglip work:

        L = - 1/N sum(log(sim(x_ii / tau)) + b + 1 / (N+1) sum(log(1 - sim(x_ij / tau + b))
        where sim is log-sigmoid = -log(1 - e^-x)

        Bias controls is an offset value on the input of the sigmoid changing where the loss operates.
        Larger bias logits are more negative -> Reduces flatness (In some correct ranges)
        Generally speaking the bias helps to control the region of negatives to avoid saturating gradients too soon.

        tau temperature instead rescales similarity before the sigmoid or softmax.
        Higher taus mean more stable training but also weaker gradients with smoother probs (logits are smaller).
        Lower taus mean larger logits and easier to overfit or saturate (hit saturation earlier is a big problem).

        Compared to InfoNCE has fewer issues with smaller batches.

        :param zb_negative:
        :param za:
        :param zb:
        :param ignore_mask:
        :return:
        """
        # Normalization
        za = normalize_embeddings(za)
        if self.stop_grad_target:
            zb = zb.detach()

        zb = normalize_embeddings(zb)
        if zb_negative is not None:
            zb_negative = normalize_embeddings(zb_negative.detach())
            zb = torch.cat([zb, zb_negative], dim=0)

        t = self.logit_scale()
        bias = self.effective_bias()

        logits = (za @ zb.T) * t + bias  # [B, B]

        B = za.size(0)
        M = logits.size(1)
        # +1 on diag, -1 off-diag

        labels = -torch.ones((B, M), device=logits.device, dtype=logits.dtype)
        labels[torch.arange(B, device=logits.device), torch.arange(B, device=logits.device)] = 1.
        loss_mat = -logsigmoid(logits * labels)  # [B, M]
        if ignore_mask is not None:
            assert ignore_mask.shape == (B, B) and ignore_mask.dtype == torch.bool
            loss_mat[:, :B] = loss_mat[:, :B].masked_fill(ignore_mask, 0.0)

            # Preserve the same per-query sum as the unmasked SigLIP objective.
            return loss_mat.sum(dim=-1).mean()

        return loss_mat.sum(dim=-1).mean()


def masked_cosine_similarity(za: Tensor, zb: Tensor, present: Tensor):
    w = present.float()
    # Masked mean of (1 - cos)
    return ((1 - F.cosine_similarity(za, zb, dim=-1)) * w).sum() / w.sum().clamp_min(1.0)
