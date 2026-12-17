"""Closed-form k-step zero-gradient decay of a BF16 RMSprop state (alpha = 0.99).

With a zero gradient, RMSprop's square_avg update is v <- BF16(0.99 * v). Applying it
k times is O(k). jump_np(x, k) returns the result of those k steps directly, in O(1),
working on the raw 16-bit encoding x of a nonnegative BF16 value.
"""
import numpy as np


def _h(r):
    return np.where(r < 149, r - 129,
           np.where(r < 249, 20 + (r - 149) // 2,
           np.where(r < 257, 70 + (r - 249) // 3, 73)))


def _S(u):
    return 129 + u + np.maximum(u - 20, 0) + np.minimum(np.maximum(u - 70, 0), 2)


def jump_np(x, k):
    """Encoding after k zero-gradient decay steps. x: nonnegative BF16 encodings, k >= 0."""
    x = np.asarray(x, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    small = np.minimum(x, np.maximum(50, x - k))              # x <= 129
    r = 130 + (x - 130) % 128
    h = _h(r)
    L = 73 * ((x - 130) // 128) + h - k
    d = r - _S(h)
    delta = ((d > 0) & (k < h - 19)).astype(np.int64) + ((d == 2) & (k < h - 69)).astype(np.int64)
    Lm1 = np.maximum(L - 1, 0)
    pos = 128 * (Lm1 // 73) + _S(1 + Lm1 % 73) + delta     # L > 0
    nonpos = np.maximum(50, 129 + L)                         # L <= 0
    out = np.where(x <= 129, small, np.where(L > 0, pos, nonpos))
    # +inf and NaN are fixed points of v -> 0.99 * v
    return np.where(x >= 0x7F80, x, out)
