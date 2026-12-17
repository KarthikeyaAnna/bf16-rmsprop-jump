"""Compare jump_np(x, k) with k real RMSprop steps for every nonnegative finite BF16 x.

usage: python verify.py [K]   (default K = 20000; every x reaches the fixed point by k = 18620)
"""
import sys
import numpy as np
from bf16_rmsprop_jump import jump_np
from truth import step_map

K = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
T = step_map(foreach=False)
x = np.arange(T.size, dtype=np.int64)
cur = x.copy()
bad = 0
for k in range(1, K + 1):
    cur = T[cur]
    bad += int((jump_np(x, k) != cur).sum())
print(f"{x.size * K:,} comparisons (x = 0..{x.size - 1}, k = 1..{K}), {bad:,} mismatches")
sys.exit(1 if bad else 0)
