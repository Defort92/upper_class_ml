FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/lab2_rl/src

WORKDIR /workspace

RUN python -m pip install --no-cache-dir \
    "PyYAML>=6,<7" \
    "mypy>=1.13,<2" \
    "pytest>=8.3,<9" \
    "ruff>=0.8,<1" \
    "types-PyYAML>=6,<7"

COPY pyproject.toml ./
COPY lab2_rl ./lab2_rl

CMD ["python", "-m", "lab2_rl.main", "--config", "lab2_rl/configs/full.yaml"]
