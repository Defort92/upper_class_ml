FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/lab1_mtl/src

WORKDIR /workspace

RUN python -m pip install --no-cache-dir \
    "gdown>=5.2,<6" \
    "PyYAML>=6,<7" \
    "mypy>=1.13,<2" \
    "pytest>=8.3,<9" \
    "ruff>=0.8,<1" \
    "types-PyYAML>=6,<7"

COPY pyproject.toml ./
COPY lab1_mtl ./lab1_mtl

CMD ["python", "-m", "lab1_mtl.main", "--config", "lab1_mtl/configs/full.yaml"]
