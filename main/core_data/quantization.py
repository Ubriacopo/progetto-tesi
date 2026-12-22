# Since the data is too big we reduce in size using quantization.
# Each float16 can be readapted as an int8 tensor + float16 scale 1d tensor
import math

import torch

from main.utils.logging import make_logger


def dequantize_tensor(data: torch.Tensor, scales: torch.Tensor, dtype=torch.float16) -> torch.Tensor:
    if dtype != torch.float16:
        return data.to(dtype=dtype) * scales.to(dtype=dtype)

    # Rounded scales in existing shards can reconstruct slightly beyond the FP16 limit.
    scales = scales.to(dtype=dtype)
    # Keep corrupt scales visible while saturating overflows from finite scales.
    scales = scales.masked_fill(scales.isinf(), float("nan"))
    values = data.to(dtype=dtype, copy=True).mul_(scales)
    return values.nan_to_num_(nan=float("nan"))


class Float16ToInt8Quantizer:
    to_warn_on_fp32: bool = True

    def __init__(self):
        self.logger = make_logger(self.__class__.__name__)
        self.scale_range = (-127, 127)
        self.eps = 1e-8

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dtype == torch.float32:
            Float16ToInt8Quantizer.to_warn_on_fp32 and self.logger.warning(
                "The passed tensor is a float32. We will still proceed conversion by halving."
                "So will be for all further input tensors. This message won't be displayed again."
            )

            Float16ToInt8Quantizer.to_warn_on_fp32 = False
            x = x.half()

        if not (x.abs() <= torch.finfo(torch.float16).max).all():
            raise ValueError("Quantization requires finite values within the float16 range")

        # Compute in float32: 1e-8 rounds to zero in float16, including padded rows.
        min_scale = max(self.eps, torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps)
        scales = x.float().abs().amax(dim=-1, keepdim=True) / float(self.scale_range[1])
        scales = scales.clamp_min(min_scale).to(torch.float16)

        quantized = (x.float() / scales.float()).round().clamp(self.scale_range[0], self.scale_range[1]).to(torch.int8)
        return quantized, scales

    def dequantize(self, t: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return dequantize_tensor(t, scales)

    def check_loss(self, og: torch.Tensor, new: torch.Tensor, scales: torch.Tensor) \
            -> tuple[torch.Tensor, torch.Tensor]:
        og = og.float().reshape(-1, og.shape[-1])  # To 2D
        mask = og.norm(dim=-1) > 0  # When norm not zero the row is valid (used)
        og = og[mask]

        og = torch.nn.functional.normalize(og, dim=-1)

        new = self.dequantize(new, scales).float()
        new = new.reshape(-1, new.shape[-1])[mask]
        new = torch.nn.functional.normalize(new, dim=-1)

        self_cos = (og * og).sum(dim=1)
        similarity = (og * new).sum(dim=1)
        if self_cos.numel() == 0:
            return self_cos, similarity

        self_similarity = self_cos.mean().item()
        if not math.isclose(self_similarity, 1., rel_tol=1e-4):
            self.logger.warning("[SANITY CHECK FAILED] self-cos-sim: %s", self_similarity)

        mean_similarity = similarity.mean().item()
        if mean_similarity < 0.7:
            self.logger.warning("Low quantization similarity: %s", mean_similarity)

        return self_cos, similarity
