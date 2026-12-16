from pathlib import Path

import pytest
import torch

from lab3 import main
from lab3.data import split
from lab3.metrics import fd
from lab3.model import Diffusion, UNet
from lab3.train import Config, train

torch.set_num_threads(2)


def test_schedule() -> None:
    a = Diffusion(1000, "cpu").bar
    assert torch.all(a[1:] < a[:-1]) and 0 < a[-1] < 1e-6 and a[0] < 1


def test_forward() -> None:
    d = Diffusion(20, "cpu")
    x = torch.ones(2, 1, 28, 28)
    t = torch.tensor([0, 19])
    h = d.q_sample(x, t, torch.zeros_like(x))
    assert h.shape == x.shape and torch.allclose(h[:, 0, 0, 0], d.bar[t].sqrt())


def test_shapes_gradients_and_condition() -> None:
    net = UNet(8)
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([1, 2])
    h = net(x, t, t)
    assert h.shape == x.shape and not torch.allclose(h, net(x, t, t + 1))
    h.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("ddpm", [True, False])
def test_sampling(ddpm: bool) -> None:
    d = Diffusion(10, "cpu")
    x = d.sample(UNet(8), torch.arange(3), 10 if ddpm else 4, 2.0, ddpm)
    assert x.shape == (3, 1, 28, 28) and x.abs().max() <= 1


def test_inverse() -> None:
    d = Diffusion(100, "cpu")
    x = torch.rand(3, 1, 28, 28)
    noise = torch.randn_like(x)
    h = d.q_sample(x, torch.zeros(3, dtype=torch.long), noise)
    assert torch.allclose(d.reverse(h, noise, 0, -1, True), x, atol=1e-6)


def test_split() -> None:
    labels = torch.arange(10).repeat(6000)
    a, b = split(labels, 42, 5500)
    assert len(set(torch.cat([a, b]).tolist())) == 60000
    assert labels[a].bincount().tolist() == [5500] * 10


def test_distance() -> None:
    a = torch.randn(100, 8)
    assert fd(a, a) < 1e-6
    assert fd(a, a + 1) == pytest.approx(8)


def test_resume(tmp_path: Path) -> None:
    pair = torch.randn(20, 1, 28, 28), torch.arange(10).repeat(2)
    d = Diffusion(10, "cpu")

    def fit(epochs: int, resume: Path | None) -> UNet:
        torch.manual_seed(10)
        c = Config(width=8, steps=10, ddim=4, epochs=epochs, batch=10)
        model, history, _ = train(c, tmp_path, pair, pair, d, resume)
        assert len(history) == epochs
        return model

    first = fit(1, None)
    resumed = fit(2, tmp_path / "last.pt")
    direct = fit(2, None)
    assert not torch.equal(first.start.weight, resumed.start.weight)
    assert torch.equal(direct.start.weight, resumed.start.weight)


def test_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pair = torch.rand(50, 1, 28, 28), torch.arange(10).repeat(5)
    monkeypatch.setattr(main, "load", lambda *_: (pair, pair, pair))
    main.run(
        Config(width=8, steps=10, ddim=4, epochs=1, samples=20, repeats=1, judge_epochs=1),
        "smoke",
        tmp_path,
        tmp_path,
        "cpu",
        None,
    )
    assert "data:image/png" in (tmp_path / "report.html").read_text(encoding="utf8")
