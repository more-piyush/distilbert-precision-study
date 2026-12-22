"""Precision modes, and an Adam whose only difference between modes is how weights are STORED."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Mode:
    weights: torch.dtype            # dtype the model's weights are held and multiplied in
    autocast: torch.dtype = None    # mixed precision: float32 weights, 16-bit matrix multiplies
    rounding: str = "nearest"       # how an updated weight returns to its dtype: nearest | stochastic | master
    torch_adam: bool = False        # plain torch.optim.Adam: its moments are 16-bit too


F32, F16, B16 = torch.float32, torch.float16, torch.bfloat16
MODES = {
    "fp32":        Mode(F32),
    "fp16-mixed":  Mode(F32, autocast=F16),             # with loss scaling
    "bf16-mixed":  Mode(F32, autocast=B16),
    # pure 16-bit weights; Adam's moments stay float32 in the next four
    "bf16-true":   Mode(B16),
    "bf16-sr":     Mode(B16, rounding="stochastic"),    # fix 1: stochastic rounding, no extra weight copy
    "bf16-master": Mode(B16, rounding="master"),        # fix 2: keep a float32 master copy
    "fp16-true":   Mode(F16),
    # everything 16-bit, as in `model.half()` + torch.optim.Adam
    "bf16-naive":  Mode(B16, torch_adam=True),
    "fp16-naive":  Mode(F16, torch_adam=True),
}


def stochastic_round_bf16(x, generator=None):
    """Round float32 to one of its two bfloat16 neighbours, with probability set by distance.

    bfloat16 is float32 without the low 16 bits, so adding a random 16-bit integer to the raw
    bits and then dropping the low 16 rounds away from zero with probability (low bits) / 2^16.
    The result is unbiased: E[round(x)] = x.
    """
    bits = x.view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, device=x.device, dtype=torch.int32, generator=generator)
    return ((bits + noise) & -65536).view(torch.float32).to(B16)


def flatten_parameters(model):
    """Make all weights (and gradients) views into one flat tensor, so optimizer cost is a few big ops."""
    ps = list(model.parameters())
    flat = torch.cat([p.data.reshape(-1) for p in ps])
    grad, i = torch.zeros_like(flat), 0
    for p in ps:
        n = p.numel()
        p.data = flat[i:i + n].view_as(p)
        p.grad = grad[i:i + n].view_as(p)
        i += n
    return flat, grad


class FlatAdam(torch.optim.Optimizer):
    """Adam with float32 moments and float32 update arithmetic, for any weight dtype."""

    CHUNK = 1 << 22

    def __init__(self, params, flat, grad, lr, rounding="nearest", betas=(0.9, 0.999), eps=1e-8, seed=0):
        super().__init__(params, dict(lr=lr))
        self.flat, self.g, self.rounding, self.betas, self.eps, self.t = flat, grad, rounding, betas, eps, 0
        self.m = torch.zeros_like(flat, dtype=F32)
        self.v = torch.zeros_like(self.m)
        self.master = flat.float().clone() if rounding == "master" else None
        self.gen = torch.Generator(flat.device).manual_seed(seed + 12345)   # leaves dropout's stream alone

    @property
    def stored(self):
        """The weights that carry information to the next step."""
        return self.flat if self.master is None else self.master

    @torch.no_grad()
    def step(self, closure=None):
        self.t += 1
        b1, b2 = self.betas
        lr = self.param_groups[0]["lr"] / (1 - b1 ** self.t)
        # in chunks, so temporary buffers stay small and do not distort the memory comparison
        for i in range(0, self.flat.numel(), self.CHUNK):
            c = slice(i, i + self.CHUNK)
            g, m, v, w = self.g[c].float(), self.m[c], self.v[c], self.flat[c]
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v / (1 - b2 ** self.t)).sqrt_().add_(self.eps)
            if self.rounding == "master":
                w.copy_(self.master[c].addcdiv_(m, denom, value=-lr))
            elif w.dtype == F32:
                w.addcdiv_(m, denom, value=-lr)
            else:
                new = w.float().addcdiv_(m, denom, value=-lr)
                w.copy_(stochastic_round_bf16(new, self.gen) if self.rounding == "stochastic" else new)

    def zero_grad(self, set_to_none=False):
        self.g.zero_()   # gradients are views into one buffer, so never drop them
