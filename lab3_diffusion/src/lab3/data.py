import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import torch
from torch import Tensor

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
HASHES = {
    "train-images-idx3-ubyte": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte": "bb300cfdad3c16e7a12a480ee83cd310",
}


def read(root: Path, name: str) -> Tensor:
    path = root / "FashionMNIST" / "raw" / (name + ".gz")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + path.name, timeout=120) as response:
            data: bytes = response.read()
    else:
        data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Corrupt archive: {path}")
    if not path.exists():
        path.write_bytes(data)
    buf = bytearray(gzip.decompress(data))
    n = 60000 if name.startswith("train") else 10000
    image = "images" in name
    header = struct.pack(">IIII", 2051, n, 28, 28) if image else struct.pack(">II", 2049, n)
    if not buf.startswith(header):
        raise ValueError("Invalid IDX header")
    x = torch.frombuffer(buf, dtype=torch.uint8, offset=len(header))
    return x.reshape(n, 1, 28, 28).float() / 127.5 - 1 if image else x.reshape(n).long()


Pair = tuple[Tensor, Tensor]


def split(labels: Tensor, seed: int, per_class: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.where(labels == i)[0] for i in range(10)])
    ids = ids.gather(1, torch.rand(ids.shape, generator=gen).argsort(1))
    return ids[:, 500 : 500 + per_class].flatten(), ids[:, :500].flatten()


def load(root: Path, device: str, seed: int, per_class: int) -> tuple[Pair, Pair, Pair]:
    def pair(prefix: str) -> Pair:
        return (
            read(root, prefix + "-images-idx3-ubyte").to(device),
            read(root, prefix + "-labels-idx1-ubyte").to(device),
        )

    x, y = pair("train")
    train, val = split(y.cpu(), seed, per_class)
    return (x[train], y[train]), (x[val], y[val]), pair("t10k")
