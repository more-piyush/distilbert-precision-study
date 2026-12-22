"""Correctness checks; no data or model needed.  Run:  python tests/test_precision.py"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision import B16, F32, FlatAdam, flatten_parameters, stochastic_round_bf16

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_matches_torch_adam():
    torch.manual_seed(0)
    a = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 2)).to(DEV)
    b = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 2)).to(DEV)
    b.load_state_dict(a.state_dict())
    flat, grad = flatten_parameters(a)
    oa, ob = FlatAdam(a.parameters(), flat, grad, 1e-3), torch.optim.Adam(b.parameters(), lr=1e-3)
    for _ in range(100):
        x = torch.randn(32, 8, device=DEV)
        for m, o in ((a, oa), (b, ob)):
            m(x).square().sum().backward(); o.step(); o.zero_grad()
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p, q, atol=2e-6), (p - q).abs().max()


def test_stochastic_rounding():
    for value in (0.0512345, -0.0512345, 1.9999, -3e-6):
        x = torch.full((400_000,), value, device=DEV, dtype=F32)
        r = stochastic_round_bf16(x).float()
        assert len(r.unique()) == 2, "must hit exactly the two neighbours"
        gap = (r.max() - r.min()).item()
        assert r.min().item() <= value <= r.max().item() and gap <= abs(value) * 2 ** -7 * 1.001
        assert abs(r.double().mean().item() - value) < 5 * gap / 2 / 400_000 ** 0.5, "must be unbiased"
    exact = torch.tensor([0.0, 0.5, -1.0, 0.0078125], device=DEV)
    assert torch.equal(stochastic_round_bf16(exact).float(), exact), "exact values must not move"


def test_small_updates():
    """100 Adam steps of about 1e-5 on a weight of 1: lost by nearest rounding, kept by both fixes."""
    moved = {}
    for rounding in ("nearest", "stochastic", "master"):
        flat, grad = torch.ones(50_000, device=DEV, dtype=B16), torch.zeros(50_000, device=DEV, dtype=B16)
        opt = FlatAdam([torch.nn.Parameter(flat)], flat, grad, 1e-5, rounding)
        for _ in range(100):
            grad.fill_(1.0); opt.step()
        moved[rounding] = 1 - opt.stored.double().mean().item()
    assert moved["nearest"] == 0, moved
    assert abs(moved["stochastic"] - 1e-3) < 1e-4 and abs(moved["master"] - 1e-3) < 1e-5, moved


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
