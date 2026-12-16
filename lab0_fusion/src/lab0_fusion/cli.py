"""Command line interface for laboratory 0."""

from __future__ import annotations

import argparse
from pathlib import Path

from lab0_fusion.config import load_config
from lab0_fusion.experiment import run_experiment


def main() -> None:
    """Load a configuration and execute the complete experiment."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML config")
    args = parser.parse_args()
    run_experiment(load_config(args.config))


if __name__ == "__main__":
    main()
