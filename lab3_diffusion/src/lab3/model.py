import math

import torch
from torch import Tensor, nn


def conv(a: int, b: int) -> nn.Conv2d:
    return nn.Conv2d(a, b, 3, padding=1)


class Block(nn.Module):
    def __init__(self, a: int, b: int, dim: int) -> None:
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), conv(a, b))
        self.cond = nn.Linear(dim, b)
        self.last = nn.Sequential(nn.GroupNorm(8, b), nn.SiLU(), conv(b, b))
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        h = self.first(x) + self.cond(c)[:, :, None, None]
        out: Tensor = self.skip(x) + self.last(h)
        return out


class UNet(nn.Module):
    freq: Tensor

    def __init__(self, w: int = 32) -> None:
        super().__init__()
        d = 4 * w
        self.register_buffer("freq", torch.exp(-math.log(10000) * torch.arange(w) / w))
        self.time = nn.Sequential(nn.Linear(2 * w, d), nn.SiLU(), nn.Linear(d, d))
        self.label = nn.Embedding(11, d)  # 10 is the unconditional token
        self.start = conv(1, w)
        self.a = Block(w, w, d)
        self.down = nn.Conv2d(w, 2 * w, 4, 2, 1)
        self.b = Block(2 * w, 2 * w, d)
        self.middle = nn.Conv2d(2 * w, d, 4, 2, 1)
        self.m1 = Block(d, d, d)
        self.m2 = Block(d, d, d)
        self.up1 = nn.ConvTranspose2d(d, 2 * w, 4, 2, 1)
        self.c = Block(d, 2 * w, d)
        self.up2 = nn.ConvTranspose2d(2 * w, w, 4, 2, 1)
        self.e = Block(2 * w, w, d)
        self.end = nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), conv(w, 1))

    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
        phase = t[:, None] * self.freq
        cond = self.time(torch.cat([phase.sin(), phase.cos()], 1)) + self.label(y)
        a = self.a(self.start(x), cond)
        b = self.b(self.down(a), cond)
        h = self.m2(self.m1(self.middle(b), cond), cond)
        h = self.c(torch.cat([self.up1(h), b], 1), cond)
        out: Tensor = self.end(self.e(torch.cat([self.up2(h), a], 1), cond))
        return out


class Diffusion:
    def __init__(self, steps: int, device: str) -> None:
        # Cosine schedule also reaches near-pure noise in short smoke tests.
        u = torch.linspace(0, 1, steps + 1, device=device, dtype=torch.float64)
        f = ((u + 0.008) / 1.008 * math.pi / 2).cos().square()
        self.bar = (f[1:] / f[:-1]).clamp(0.001, 1).cumprod(0).float()
        self.steps = steps

    def q_sample(self, x: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        a = self.bar[t, None, None, None]
        return a.sqrt() * x + (1 - a).sqrt() * noise

    def reverse(self, x: Tensor, eps: Tensor, i: int, j: int, ddpm: bool) -> Tensor:
        a = self.bar[i]
        clean = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        if j < 0:
            return clean
        b = self.bar[j]
        if ddpm:
            if j != i - 1:
                raise ValueError("DDPM requires adjacent steps")
            beta = 1 - a / b
            mean = (b.sqrt() * beta * clean + (a / b).sqrt() * (1 - b) * x) / (1 - a)
            return mean + (beta * (1 - b) / (1 - a)).sqrt() * torch.randn_like(x)
        return b.sqrt() * clean + (1 - b).sqrt() * eps

    @torch.no_grad()
    def sample(
        self,
        net: UNet,
        y: Tensor,
        steps: int,
        scale: float,
        ddpm: bool = False,
        trace: list[Tensor] | None = None,
    ) -> Tensor:
        if not 2 <= steps <= self.steps or (ddpm and steps != self.steps):
            raise ValueError("Invalid sampler length")
        times = [*torch.linspace(self.steps - 1, 0, steps).round().long().tolist(), -1]
        x = torch.randn(len(y), 1, 28, 28, device=y.device)
        labels = torch.cat([torch.full_like(y, 10), y])
        for k in range(steps):
            if trace is not None and k in {0, steps // 4, steps // 2, 3 * steps // 4}:
                trace.append(x[:10].clone())
            t = torch.full_like(y, times[k])
            with torch.autocast("cuda", enabled=x.is_cuda):
                if scale == 1:
                    eps = net(x, t, y).float()
                else:
                    null, cond = net(x.repeat(2, 1, 1, 1), t.repeat(2), labels).float().chunk(2)
                    eps = null + scale * (cond - null)
            x = self.reverse(x, eps, times[k], times[k + 1], ddpm)
        if trace is not None:
            trace.append(x[:10])
        return x
