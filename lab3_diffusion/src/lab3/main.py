import argparse
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

from .data import Pair, load
from .metrics import accuracy, baseline, evaluate, fit
from .model import Diffusion, UNet
from .report import grid, render
from .train import Config, sync, train


def benchmark(
    folder: Path, c: Config, net: UNet, d: Diffusion, training: Pair, real: Pair
) -> dict[str, Any]:
    torch.manual_seed(c.seed)
    judge = fit(training, c.judge_epochs)
    judge_score = accuracy(judge, real)
    print("Classifier", judge_score, flush=True)
    device = training[0].device.type
    y = torch.arange(10, device=device).repeat(c.samples // 10)
    with torch.no_grad():
        ref = torch.cat([judge.features(b) for b in torch.split(real[0], 256)])
    specs = [
        ("Gaussian", 0, 1.0),
        ("DDPM", c.steps, 1.0),
        ("DDIM", c.ddim, 1.0),
        ("DDIM", c.ddim, 0.5),
        ("DDIM", c.ddim, 2.0),
        ("DDIM", c.ddim, 4.0),
    ]
    scores: list[dict[str, Any]] = []
    grids = []
    for method, steps, scale in specs:
        key = f"{method}_{steps}_w{scale:g}"
        grids.append(key)
        for rep in range(c.repeats):
            seed = c.seed + 1000 + rep
            torch.manual_seed(seed)
            trace: list[Tensor] = []
            sync(device)
            start = time.perf_counter()
            if steps == 0:
                x = baseline(training, y)
            else:
                chunks = []
                for idx, batch in enumerate(torch.split(y, 100)):
                    record = idx == 0 and rep == 0 and method == "DDIM" and scale == 1
                    chunks.append(
                        d.sample(
                            net, batch, steps, scale, method == "DDPM", trace if record else None
                        )
                    )
                x = torch.cat(chunks)
            sync(device)
            seconds = time.perf_counter() - start
            if not torch.isfinite(x).all():
                raise ArithmeticError(key)
            if trace:
                grid(folder / "reverse.png", torch.cat(trace))
            if rep == 0:
                grid(folder / (key + ".png"), x[:60])
            metrics = evaluate(judge, (x, y), ref, training[0])
            torch.manual_seed(seed)
            tstr = accuracy(fit((x, y), 10), real)
            scores.append(dict(method=key, seed=seed, **metrics, tstr=tstr, seconds=seconds))
            print(scores[-1], flush=True)

    def summary(scale: int, metric: str) -> float:
        return statistics.mean(
            float(r[metric]) for r in scores if r["method"] == f"DDIM_{c.ddim}_w{scale}"
        )

    finding = "При увеличении веса с 1 до 4 средняя точность изменилась с {:.1%} до {:.1%}, а разнообразие с {:.2f} до {:.2f}.".format(
        summary(1, "accuracy"),
        summary(4, "accuracy"),
        summary(1, "diversity"),
        summary(4, "diversity"),
    )
    return dict(judge=judge_score, scores=scores, grids=grids, finding=finding)


def run(c: Config, mode: str, root: Path, folder: Path, device: str, resume: Path | None) -> None:
    if (
        c.samples % 10
        or c.samples < 20
        or not 2 <= c.ddim <= c.steps
        or c.steps < 5
        or c.epochs < 1
    ):
        raise ValueError("Invalid experiment size")
    if (folder / "last.pt").exists() and resume is None and mode == "full":
        raise FileExistsError("Use --resume or choose another output directory")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(c.seed)
    gpu = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(mode, gpu, torch.__version__, asdict(c), flush=True)
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(asdict(c)))
    training, val, test = load(root, device, c.seed, c.per_class)
    d = Diffusion(c.steps, device)
    x, y = training
    examples = torch.stack([x[y == i][:4] for i in range(10)], 1).flatten(0, 1)
    grid(folder / "real.png", examples)
    noise = torch.randn_like(examples[:10])
    grid(
        folder / "forward.png",
        torch.cat(
            [
                d.q_sample(examples[:10], t.expand(10), noise)
                for t in torch.linspace(0, c.steps - 1, 5, device=device).long()
            ]
        ),
    )
    net, history, bins = train(c, folder, training, val, d, resume)
    final = mode == "full"
    results = benchmark(folder, c, net, d, training, test if final else val)
    results.update(
        mode=mode,
        config=asdict(c),
        device=gpu,
        torch=str(torch.__version__),
        sizes=[len(x), len(val[0]), len(test[0])],
        counts=y.bincount().tolist(),
        history=history,
        bins=bins,
        split="test" if final else "validation",
        samples=c.samples,
    )
    (folder / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    render(folder)
    print("Complete", folder / "report.html", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["full", "preflight", "smoke", "report"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.mode == "report":
        render(args.out)
        return
    config = Path(__file__).resolve().parents[2] / "configs" / "full.yaml"
    c = Config(**yaml.safe_load(config.read_text()))
    if args.mode == "smoke":
        c = replace(
            c,
            epochs=1,
            steps=20,
            width=8,
            per_class=100,
            judge_epochs=1,
            samples=20,
            repeats=1,
            ddim=5,
        )
    elif args.mode == "preflight":
        c = replace(c, epochs=1, judge_epochs=1, samples=30, repeats=1)
    elif args.epochs:
        c = replace(c, epochs=args.epochs)
    run(
        c,
        args.mode,
        args.root,
        args.out / args.mode,
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        args.resume,
    )


if __name__ == "__main__":
    main()
