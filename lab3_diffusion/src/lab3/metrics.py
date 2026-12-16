import torch
from torch import Tensor, nn

from .data import Pair


class Judge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

    def forward(self, x: Tensor) -> Tensor:
        z: Tensor = self.head(self.features(x))
        return z


def fit(data: Pair, epochs: int) -> Judge:
    x, y = data
    model = Judge().to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for ids in torch.split(torch.randperm(len(x), device=x.device), 256):
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            opt.zero_grad()
            torch.autograd.backward(loss)
            opt.step()
    return model.eval()


@torch.no_grad()
def accuracy(net: Judge, data: Pair) -> float:
    x, y = data
    return float((torch.cat([net(b).argmax(1) for b in torch.split(x, 256)]) == y).float().mean())


def fd(a: Tensor, b: Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    ca, cb = a.T.cov(), b.T.cov()
    vals, vecs = torch.linalg.eigh(ca)
    root = (vecs * vals.clamp_min(0).sqrt()) @ vecs.T
    cross = torch.linalg.eigvalsh(root @ cb @ root).clamp_min(0).sqrt().sum()
    return max(
        0.0, float((a.mean(0) - b.mean(0)).square().sum() + ca.trace() + cb.trace() - 2 * cross)
    )


@torch.no_grad()
def evaluate(net: Judge, generated: Pair, reference: Tensor, train: Tensor) -> dict[str, float]:
    x, y = generated
    h = net.features(x)
    pred = net.head(h).argmax(1)
    distances = torch.cdist(x.flatten(1), train.flatten(1))
    diversity = torch.stack([torch.pdist(h[y == i]).mean() for i in range(10)]).mean()
    return {
        "accuracy": float((pred == y).float().mean()),
        "fd": fd(h, reference),
        "diversity": float(diversity),
        "nearest_rmse": float(distances.min(1).values.mean() / 28),
    }


def baseline(train: Pair, y: Tensor) -> Tensor:
    x, labels = train
    means = torch.stack([x[labels == i].mean(0) for i in range(10)])
    stds = torch.stack([x[labels == i].std(0) for i in range(10)])
    return (means[y] + stds[y] * torch.randn_like(means[y])).clamp(-1, 1)
