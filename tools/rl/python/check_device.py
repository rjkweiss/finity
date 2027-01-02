"""
Check Apple MPS support for the PyTorch operations used by the learner.
"""
from __future__ import annotations

import platform
import sys

import torch

print(
    f"python {sys.version.split()[0]} on {platform.platform()} "
    f"({platform.machine()})"
)
print(
    f"torch {torch.__version__}; mps built: {torch.backends.mps.is_built()}, "
    f"available: {torch.backends.mps.is_available()}"
)
if not torch.backends.mps.is_available():
    print(
        "MPS is not available. Check: Apple silicon, macOS 14 or later, "
        "Python 3.10 or later, a torch build with MPS."
    )
    sys.exit(1)

dev = torch.device("mps")
torch.manual_seed(0)
x = torch.randn(64, 431, device=dev)
mask = torch.rand(64, 448, device=dev) > 0.5
mask[:, 0] = True
checks = {
    "linear + tanh": lambda: torch.tanh(torch.nn.Linear(431, 256).to(dev)(x)),
    "masked_fill": lambda: torch.randn(64, 448, device=dev).masked_fill(
        ~mask, -1e9
    ),
    "log_softmax + gather": lambda: torch.log_softmax(
        torch.randn(64, 448, device=dev), -1
    ).gather(
        -1,
        torch.zeros(64, 1, dtype=torch.long, device=dev),
    ),
    "rand_like + clamp_ + log": lambda: torch.log(
        -torch.log(torch.rand_like(x).clamp_(1e-10, 1 - 1e-7))
    ),
    "argmax": lambda: torch.randn(64, 448, device=dev).argmax(-1),
    "index with tensor": lambda: x[torch.as_tensor([3, 1, 2], device=dev)],
    "backward + Adam step": lambda: _train_step(dev),
    "torch.max / clamp (PPO loss)": lambda: torch.max(
        -x * 2, -x * torch.clamp(x, 0.8, 1.2)
    ).mean(),
}


def _train_step(device):
    """
    Run one Adam update with gradient clipping on the shared probe input.
    Args:
        device: Torch device matching the probe input.
    Returns:
        Loss tensor from the forward pass.
    """
    net = torch.nn.Linear(431, 8).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    loss = net(x).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
    opt.step()
    return loss


failed = 0
for name, fn in checks.items():
    try:
        fn()
        torch.mps.synchronize()
        print(f"ok    {name}")
    except Exception as exc:  # noqa: BLE001 - report every failure
        failed += 1
        print(f"FAIL  {name}: {exc}")

print(
    "all good: the learner will run on MPS"
    if not failed else f"{failed} check(s) failed"
)
sys.exit(1 if failed else 0)
