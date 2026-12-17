import numpy as np
import pytest
import torch

from bf16_rmsprop_jump import jump_encoding, jump_np, rmsprop_zero_grad_steps_
from truth import step_map

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def T():
    return step_map(foreach=False)


def test_numpy_matches_rmsprop_all_x(T):
    x = np.arange(T.size, dtype=np.int64)
    cur = x.copy()
    for k in range(1, 400):
        cur = T[cur]
        assert np.array_equal(jump_np(x, k), cur), k


@pytest.mark.parametrize("device", DEVICES)
def test_torch_matches_numpy_per_element_k(device):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 0x7F80, (200_000,), generator=g, dtype=torch.int32)
    k = torch.randint(0, 20_000, (200_000,), generator=g, dtype=torch.int32)
    got = jump_encoding(x.to(device), k.to(device)).cpu().numpy()
    assert np.array_equal(got, jump_np(x.numpy(), k.numpy()))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("foreach", [False, True])
def test_matches_real_optimizer_steps(device, foreach):
    if device == "cpu" and foreach:
        pytest.skip("CPU _foreach_mul_ rounds alpha to bf16 (pytorch/pytorch#208382)")
    g = torch.Generator().manual_seed(1)
    v0 = torch.rand(4096, generator=g).mul(10).bfloat16().to(device)
    p = torch.zeros_like(v0, requires_grad=True)
    opt = torch.optim.RMSprop([p], lr=1e-2, alpha=0.99, foreach=foreach)
    p.grad = torch.zeros_like(p)
    opt.step()
    opt.state[p]["square_avg"].copy_(v0)
    for _ in range(300):
        opt.step()
    expected = opt.state[p]["square_avg"]
    got = rmsprop_zero_grad_steps_(v0.clone(), 300)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(p.detach(), torch.zeros_like(p))  # parameter does not move


def test_inf_and_nan_are_fixed():
    x = np.array([0x7F80, 0x7FC0])
    assert np.array_equal(jump_np(x, 10), x)
    assert torch.equal(jump_encoding(torch.tensor(x, dtype=torch.int32), 10), torch.tensor(x, dtype=torch.int32))
