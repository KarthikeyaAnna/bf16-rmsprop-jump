"""PyTorch version of the jump formula: works on CPU and CUDA, with a per-element step count.

A lazy optimizer that skips rows with zero gradient can call this when a row becomes active
again, passing the number of skipped steps for each element.
"""
import torch

_BF16_INF = 0x7F80


def _h(r):
    return torch.where(r < 149, r - 129,
           torch.where(r < 249, 20 + torch.div(r - 149, 2, rounding_mode="floor"),
           torch.where(r < 257, 70 + torch.div(r - 249, 3, rounding_mode="floor"),
                       torch.full_like(r, 73))))


def _S(u):
    return 129 + u + (u - 20).clamp_min(0) + (u - 70).clamp(0, 2)


def jump_encoding(x, k):
    """x: int32 tensor of nonnegative BF16 encodings; k: int tensor or int, >= 0 (broadcasts)."""
    k = torch.as_tensor(k, dtype=x.dtype, device=x.device)
    small = torch.minimum(x, (x - k).clamp_min(50))
    r = 130 + torch.remainder(x - 130, 128)
    h = _h(r)
    L = 73 * torch.div(x - 130, 128, rounding_mode="floor") + h - k
    d = r - _S(h)
    delta = ((d > 0) & (k < h - 19)).to(x.dtype) + ((d == 2) & (k < h - 69)).to(x.dtype)
    Lm1 = (L - 1).clamp_min(0)
    pos = 128 * torch.div(Lm1, 73, rounding_mode="floor") + _S(1 + torch.remainder(Lm1, 73)) + delta
    nonpos = (129 + L).clamp_min(50)
    out = torch.where(x <= 129, small, torch.where(L > 0, pos, nonpos))
    # +inf and NaN are fixed points of v -> 0.99 * v
    return torch.where(x >= _BF16_INF, x, out)


def rmsprop_zero_grad_steps_(square_avg, k):
    """In place: apply k zero-gradient RMSprop (alpha=0.99) decay steps to a BF16 square_avg."""
    if square_avg.dtype != torch.bfloat16:
        raise TypeError("square_avg must be bfloat16")
    x = square_avg.view(torch.int16).to(torch.int32) & 0xFFFF
    square_avg.copy_(jump_encoding(x, k).to(torch.int16).view(torch.bfloat16))
    return square_avg
