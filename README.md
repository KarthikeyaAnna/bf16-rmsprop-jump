# bf16-rmsprop-jump

An exact O(1) formula for **k zero-gradient RMSprop steps on a BF16 state** (alpha = 0.99).

## Problem

RMSprop updates `v_t = alpha * v_{t-1} + (1 - alpha) * g_t^2`. With a zero gradient for k steps the math says
`v_{t+k} = alpha^k * v_t`, but in BF16 each step rounds, so the real result is `f(f(...f(v_t)))` (k times) with
`f(v) = BF16(0.99 v)`. `alpha^k * v_t` is not bit-exact; repeating the step is exact but costs O(k).

## Formula

Let `x` be the raw 16-bit encoding of a nonnegative BF16 value. After a short transient, every 73 decay steps lower the
encoding by exactly 128 (the value halves).

For `x >= 130`:

- `r = 130 + ((x - 130) mod 128)`
- `h(r) = r - 129` if `r < 149`; `20 + floor((r - 149)/2)` if `149 <= r < 249`; `70 + floor((r - 249)/3)` if `249 <= r < 257`; `73` if `r = 257`
- `S(u) = 129 + u + max(u - 20, 0) + min(max(u - 70, 0), 2)`
- `L = 73 * floor((x - 130)/128) + h(r) - k`
- if `L > 0`: `J(x, k) = 128 * floor((L - 1)/73) + S(1 + ((L - 1) mod 73)) + delta`,
  with `d = r - S(h(r))` and `delta = [d > 0 and k < h(r) - 19] + [d = 2 and k < h(r) - 69]`
- if `L <= 0`: `J(x, k) = max(50, 129 + L)`

For `x <= 129`: `J(x, k) = min(x, max(50, x - k))`.

Reinterpret `J(x, k)` as BF16.

| Method | Cost per inactive element | Bit-exact |
|---|---|---|
| Repeat the decay k times | O(k) | yes |
| `alpha**k * v` | O(1) | no |
| This formula | O(1) | yes (verified configuration) |

No lookup table, no iterated multiplication, no floating-point power.

## Verify

```
pip install torch numpy
python verify.py
```

`verify.py` takes the one-step map from `torch.optim.RMSprop.step()` itself (zero gradient, `foreach=False`) and checks
`J(x, k)` against k real steps for every nonnegative finite BF16 `x` and `k = 1..20000`:
652,800,000 comparisons, 0 mismatches (PyTorch 2.12, CPU).

## PyTorch tensors, CPU and CUDA

```python
import torch
from bf16_rmsprop_jump import rmsprop_zero_grad_steps_

square_avg = ...                     # bf16 RMSprop state of rows that were inactive
skipped = ...                        # int tensor: zero-gradient steps skipped, per element
rmsprop_zero_grad_steps_(square_avg, skipped)   # bit-identical to running those steps
```

`jump_encoding(x, k)` is the same formula on int32 encodings; `k` may differ per element.

## Which PyTorch paths it matches

One-step decay map compared with the CPU `foreach=False` map over all 32,640 encodings (`python cuda_check.py`):

| Device | `foreach=False` | `foreach=True` |
|---|---|---|
| CUDA (RTX 2080 Ti, RTX 2050; PyTorch 2.12, 2.16 nightly, 2.17 source) | same | same |
| CPU | same | differs at 14,488 encodings |

CPU `foreach=True` differs because in-place `torch._foreach_mul_` rounds the scalar 0.99 to BF16 (0.98828125) on CPU
([pytorch/pytorch#208382](https://github.com/pytorch/pytorch/issues/208382), fix in
[#199562](https://github.com/pytorch/pytorch/pull/199562)). The default CUDA path (`foreach=True`) is covered.

+inf and NaN are fixed points of the decay and are returned unchanged.

## Tests

```
pip install pytest
python -m pytest -q tests
```

## Scope

Derived for BF16, `alpha = 0.99`, `momentum = 0`, `centered = False`, `weight_decay = 0` (with these, a zero gradient
leaves the parameter unchanged and only decays the state). The periodicity of repeated rounding is a known principle; I have
not found this closed form for an optimizer catch-up in prior work.
