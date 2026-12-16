FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY lab0_fusion/src ./lab0_fusion/src
RUN python -m pip install --upgrade pip && python -m pip install -e ".[dev]"

COPY lab0_fusion ./lab0_fusion

CMD ["lab0-fusion", "--config", "lab0_fusion/configs/smoke.yaml"]
