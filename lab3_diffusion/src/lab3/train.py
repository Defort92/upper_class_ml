import copy
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .data import Pair
from .model import Diffusion, UNet
from .report import grid


@dataclass(frozen=True)
class Config:
    epochs: int = 50
    seed: int = 42
    width: int = 32
    batch: int = 128
    steps: int = 1000
    per_class: int = 5500
    lr: float = 0.0002
    dropout: float = 0.15
    ema: float = 0.999
    judge_epochs: int = 5
    samples: int = 500
    repeats: int = 3
    ddim: int = 50


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def validate(net: UNet, d: Diffusion, pair: Pair, c: Config) -> list[float]:
    x, y = pair
    gen = torch.Generator(device=x.device).manual_seed(c.seed)
    t = torch.randperm(len(y), device=y.device, generator=gen) % d.steps
    noise = torch.randn(x.shape, device=x.device, generator=gen)
    noisy = d.q_sample(x, t, noise)
    errors = torch.cat(
        [
            (net(noisy[i], t[i], y[i]) - noise[i]).square().mean((1, 2, 3))
            for i in torch.split(torch.arange(len(y), device=y.device), c.batch)
        ]
    )
    return [float(errors[(t * 5 // d.steps) == k].mean()) for k in range(5)]


History = list[dict[str, float]]


def train(
    c: Config, folder: Path, pair: Pair, val: Pair, d: Diffusion, resume: Path | None
) -> tuple[UNet, History, list[float]]:
    x, y = pair
    device = x.device.type
    net = UNet(c.width).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr)
    scaler = torch.GradScaler("cuda", enabled=x.is_cuda)
    history: History = []
    bins: list[float] = []
    params = asdict(c)
    for k in ("epochs", "judge_epochs", "samples", "repeats", "ddim"):
        params.pop(k)
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["params"] != params:
            raise ValueError("Checkpoint parameters differ")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        bins = state["bins"]
        print("Restored epoch", len(history))
    if len(history) > c.epochs:
        raise ValueError("Target epoch precedes checkpoint")
    checkpoint = folder / "last.pt"
    for epoch in range(len(history) + 1, c.epochs + 1):
        torch.manual_seed(c.seed + epoch)
        sync(device)
        start = time.perf_counter()
        total = torch.zeros((), device=device)
        batches = torch.split(torch.randperm(len(x), device=device), c.batch)
        for step, ids in enumerate(batches, 1):
            t = torch.randint(d.steps, (len(ids),), device=device)
            noise = torch.randn_like(x[ids])
            cond = y[ids].masked_fill(torch.rand(len(ids), device=device) < c.dropout, 10)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=x.is_cuda):
                pred = net(d.q_sample(x[ids], t, noise), t, cond)
                loss = nn.functional.mse_loss(pred, noise)
            torch.autograd.backward(scaler.scale(loss))
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                n = (epoch - 1) * len(batches) + step
                decay = min(c.ema, (1 + n) / (10 + n))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
            total += loss.detach() * len(ids)
            if step % 100 == 0 or step == 1:
                print(
                    f"epoch {epoch}/{c.epochs} batch {step}/{len(batches)} mse={float(loss.detach()):.5f}",
                    flush=True,
                )
        bins = validate(ema, d, val, c)
        row = {
            "epoch": epoch,
            "train": float(total / len(x)),
            "val": sum(bins) / 5,
            "seconds": round(time.perf_counter() - start, 2),
            "peak_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if x.is_cuda else 0.0,
        }
        if not all(torch.isfinite(torch.tensor(list(row.values())))):
            raise ArithmeticError("Non-finite training metrics")
        history.append(row)
        print(row, flush=True)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                params=params,
                model=net.state_dict(),
                ema=ema.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                history=history,
                bins=bins,
            ),
            tmp,
        )
        tmp.replace(checkpoint)
        with (folder / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if epoch == 1 or epoch % 5 == 0 or epoch == c.epochs:
            torch.manual_seed(c.seed)
            grid(
                folder / f"epoch_{epoch:03}.png",
                d.sample(ema, torch.arange(10, device=device), c.ddim, 1.5),
            )
    return ema, history, bins
