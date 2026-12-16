FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/lab/src
WORKDIR /lab
RUN python -m pip install --no-cache-dir PyYAML==6.0.3 pillow==11.3.0 pytest==8.4.2 mypy==1.18.2 types-PyYAML==6.0.12.20250915 ruff==0.14.6
COPY pyproject.toml ./
COPY lab3_diffusion/ ./
CMD ["python","-m","lab3.main","full"]
