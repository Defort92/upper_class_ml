from __future__ import annotations

from pathlib import Path

import pytest
import torch
from lab2_rl.main import (
    BatteryEnv,
    EnergyPoint,
    QNetwork,
    aggregate,
    fixed_starts,
    generate_report,
    load_config,
)


def _points(count: int = 60) -> list[EnergyPoint]:
    return [
        EnergyPoint(f"2026-01-{index + 1:02d}", 100.0, 20.0, 1.0, index + 1)
        for index in range(count)
    ]


def test_environment_respects_battery_bounds() -> None:
    config = load_config(Path("lab2_rl/configs/smoke.yaml"))
    env = BatteryEnv(
        _points(),
        config,
        {"load_scale": 100.0, "cost_scale": 80.0, "cheap_price": 0.8, "expensive_price": 1.2},
        seed=42,
    )
    state = env.reset(0)
    assert state.shape == (6,)
    for action in [0] * 20 + [2] * 20:
        _, _, done, info = env.step(action)
        assert 0.0 <= info["soc"] <= config.capacity
        if done:
            break


def test_q_network_and_fixed_starts() -> None:
    assert QNetwork()(torch.zeros(4, 6)).shape == (4, 3)
    starts = fixed_starts(100, 14, 5)
    assert starts[0] == 0
    assert starts[-1] == 85


def test_aggregate_separates_episode_and_seed_variability() -> None:
    results = [
        {"mean_return": -2.0, "std_return": 1.0, "mean_cost": 10.0, "actions": [1, 2, 3]},
        {"mean_return": 0.0, "std_return": 1.0, "mean_cost": 12.0, "actions": [2, 3, 4]},
    ]
    combined = aggregate(results)
    assert combined["mean_return"] == -1.0
    assert combined["seed_std_return"] == 1.0
    assert combined["std_return"] == pytest.approx(2**0.5)
    assert combined["actions"] == [3, 5, 7]


def test_report_is_self_contained(tmp_path: Path) -> None:
    config = load_config(Path("lab2_rl/configs/smoke.yaml"))
    result: dict[str, object] = {
        "mean_return": -1.0,
        "std_return": 0.2,
        "mean_cost": 10.0,
        "actions": [2, 3, 5],
        "trajectory": [],
    }
    metrics = {name: dict(result) for name in ("no_battery", "random", "rule_based", "dqn")}
    metrics["dqn"]["seed_std_return"] = 0.1
    report = generate_report(tmp_path, config, metrics, [])
    text = report.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Доля действий" in text
    assert '<html lang="ru">' in text
    assert "Laboratory" not in text
    assert "\u2014" not in text
    assert "\u0451" not in text.lower()
    assert "https://" not in text
