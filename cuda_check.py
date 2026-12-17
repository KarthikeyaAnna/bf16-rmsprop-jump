"""Compare the one-step decay maps of every RMSprop path with the CPU foreach=False map."""
import numpy as np
import torch
from truth import step_map

ref = step_map(foreach=False)
devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
print(torch.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else "")
for dev in devs:
    for fe in (False, True):
        m = step_map(foreach=fe, device=dev)
        print(f"{dev:4s} foreach={fe!s:5s} same map: {np.array_equal(m, ref)} (differ at {int((m != ref).sum())})")
