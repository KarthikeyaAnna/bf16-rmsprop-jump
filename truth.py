"""Ground truth: the one-step decay map T[x] for every nonnegative finite BF16 encoding,
taken from torch.optim.RMSprop.step() itself with a zero gradient."""
import numpy as np
import torch


def step_map(foreach=False, alpha=0.99, device="cpu"):
    xs = torch.arange(0, 0x7F80, dtype=torch.int32)
    v = xs.to(torch.int16).view(torch.bfloat16).to(device)
    p = torch.zeros_like(v, requires_grad=True)
    opt = torch.optim.RMSprop([p], lr=1e-3, alpha=alpha, foreach=foreach)
    p.grad = torch.zeros_like(p)
    opt.step()
    opt.state[p]["square_avg"].copy_(v)
    opt.step()
    return opt.state[p]["square_avg"].view(torch.int16).to(torch.int32).cpu().numpy() & 0xFFFF
