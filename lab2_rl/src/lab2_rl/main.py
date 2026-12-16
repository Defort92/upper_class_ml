"""Train and evaluate a DQN battery controller on an OPSD energy time series."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import shutil
import statistics
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from torch import nn

DATA_URL = "https://raw.githubusercontent.com/jenfly/opsd/master/opsd_germany_daily.csv"


def number(value: object) -> float:
    """Narrow a value loaded from a heterogeneous metrics dictionary."""

    if not isinstance(value, (int, float)):
        raise TypeError(f"Expected a number, got {type(value).__name__}")
    return float(value)


@dataclass(frozen=True)
class Config:
    run_name: str
    seed: int
    seeds: int
    data_path: str
    episodes: int
    episode_length: int
    batch_size: int
    replay_size: int
    warmup_steps: int
    gamma: float
    learning_rate: float
    target_update: int
    validation_interval: int
    evaluation_episodes: int
    capacity: float
    max_rate: float
    efficiency: float
    degradation: float
    device: str
    output_root: str
    report_root: str


@dataclass(frozen=True)
class EnergyPoint:
    date: str
    load: float
    renewable: float
    price: float
    day_of_year: int


@dataclass(frozen=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


def load_config(path: Path) -> Config:
    raw_obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError("Configuration root must be a mapping")
    config = Config(**cast(dict[str, Any], raw_obj))
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    """Reject invalid MDP or optimization settings before a long run."""

    positive = (
        config.seeds,
        config.episodes,
        config.episode_length,
        config.batch_size,
        config.replay_size,
        config.evaluation_episodes,
    )
    if min(positive) < 1:
        raise ValueError("counts and sizes must be positive")
    if not 0.0 < config.gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if not 0.0 < config.efficiency <= 1.0:
        raise ValueError("efficiency must be in (0, 1]")
    if config.capacity <= 0 or config.max_rate <= 0:
        raise ValueError("capacity and max_rate must be positive")


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_data(path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Загрузка суточных данных OPSD об энергии из {DATA_URL}")
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "advanced-ml-lab/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def read_raw(path: Path) -> list[tuple[str, float, float, int]]:
    rows: list[tuple[str, float, float, int]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                date = datetime.strptime(row["Date"], "%Y-%m-%d")
                load = float(row["Consumption"])
                wind = float(row["Wind"])
                solar = float(row["Solar"])
            except (TypeError, ValueError):
                continue
            rows.append((row["Date"], load, wind + solar, date.timetuple().tm_yday))
    if len(rows) < 1000:
        raise RuntimeError(f"Not enough complete OPSD rows: {len(rows)}")
    return rows


def prepare_data(path: Path) -> tuple[list[EnergyPoint], int, int, dict[str, float]]:
    download_data(path)
    raw = read_raw(path)
    train_end = int(len(raw) * 0.70)
    val_end = int(len(raw) * 0.85)
    train_net = np.array([load - renewable for _, load, renewable, _ in raw[:train_end]])
    low, high = np.percentile(train_net, [10, 90])
    scale = max(high - low, 1.0)
    points: list[EnergyPoint] = []
    for date, load, renewable, day in raw:
        normalized = float(np.clip((load - renewable - low) / scale, 0.0, 1.0))
        price = 0.55 + 0.9 * normalized
        points.append(EnergyPoint(date, load, renewable, price, day))
    train_prices = [point.price for point in points[:train_end]]
    stats = {
        "load_scale": float(np.mean([point.load for point in points[:train_end]])),
        "cost_scale": float(
            np.mean(
                [
                    max(point.load - point.renewable, 0.0) * point.price
                    for point in points[:train_end]
                ]
            )
        ),
        "cheap_price": float(np.percentile(train_prices, 30)),
        "expensive_price": float(np.percentile(train_prices, 70)),
    }
    return points, train_end, val_end, stats


class BatteryEnv:
    """Finite-horizon battery MDP with discrete charge/hold/discharge actions."""

    def __init__(
        self,
        points: list[EnergyPoint],
        config: Config,
        stats: dict[str, float],
        seed: int,
    ) -> None:
        self.points = points
        self.config = config
        self.stats = stats
        self.rng = random.Random(seed)
        self.start = 0
        self.index = 0
        self.steps = 0
        self.soc = config.capacity * 0.5

    def reset(self, start: int | None = None) -> np.ndarray:
        maximum = len(self.points) - self.config.episode_length - 1
        self.start = self.rng.randint(0, maximum) if start is None else min(start, maximum)
        self.index = self.start
        self.steps = 0
        self.soc = self.config.capacity * 0.5
        return self._state()

    def _state(self) -> np.ndarray:
        point = self.points[self.index]
        angle = 2 * math.pi * point.day_of_year / 365.25
        return np.array(
            [
                self.soc / self.config.capacity,
                point.load / self.stats["load_scale"],
                point.renewable / max(point.load, 1.0),
                point.price,
                math.sin(angle),
                math.cos(angle),
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        if action not in (0, 1, 2):
            raise ValueError(f"Action must be 0, 1 or 2, got {action}")
        point = self.points[self.index]
        charge_from_grid = 0.0
        discharge_to_grid = 0.0
        if action == 0:
            charge_from_grid = min(
                self.config.max_rate,
                (self.config.capacity - self.soc) / self.config.efficiency,
            )
            self.soc += charge_from_grid * self.config.efficiency
        elif action == 2:
            discharge_to_grid = min(
                self.config.max_rate, self.soc * self.config.efficiency
            )
            self.soc -= discharge_to_grid / self.config.efficiency
        net_load = max(point.load - point.renewable, 0.0)
        grid_energy = max(net_load + charge_from_grid - discharge_to_grid, 0.0)
        throughput = charge_from_grid + discharge_to_grid
        cost = grid_energy * point.price + self.config.degradation * throughput
        reward = -cost / self.stats["cost_scale"]
        self.index += 1
        self.steps += 1
        done = self.steps >= self.config.episode_length or self.index >= len(self.points) - 1
        next_state = self._state()
        info = {
            "cost": cost,
            "grid_energy": grid_energy,
            "soc": self.soc,
            "price": point.price,
            "load": point.load,
            "renewable": point.renewable,
        }
        return next_state, reward, done, info


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(state))


def fixed_starts(length: int, episode_length: int, count: int) -> list[int]:
    maximum = max(length - episode_length - 1, 0)
    return [int(value) for value in np.linspace(0, maximum, num=count)]


Policy = Callable[[np.ndarray, BatteryEnv], int]


def evaluate_policy(
    env: BatteryEnv, policy: Policy, starts: list[int]
) -> dict[str, object]:
    returns: list[float] = []
    costs: list[float] = []
    actions = [0, 0, 0]
    sample: list[dict[str, float | int]] = []
    for episode_index, start in enumerate(starts):
        state = env.reset(start)
        total_return = 0.0
        total_cost = 0.0
        done = False
        step = 0
        while not done:
            action = policy(state, env)
            next_state, reward, done, info = env.step(action)
            actions[action] += 1
            total_return += reward
            total_cost += info["cost"]
            if episode_index == 0:
                sample.append(
                    {
                        "step": step,
                        "action": action,
                        "soc": info["soc"],
                        "price": info["price"],
                        "reward": reward,
                    }
                )
            state = next_state
            step += 1
        returns.append(total_return)
        costs.append(total_cost)
    return {
        "mean_return": statistics.mean(returns),
        "std_return": statistics.pstdev(returns),
        "mean_cost": statistics.mean(costs),
        "actions": actions,
        "trajectory": sample,
    }


def train_dqn(
    seed: int,
    config: Config,
    train_points: list[EnergyPoint],
    val_points: list[EnergyPoint],
    stats: dict[str, float],
    device: torch.device,
) -> tuple[QNetwork, list[dict[str, float]]]:
    seed_everything(seed)
    env = BatteryEnv(train_points, config, stats, seed)
    val_env = BatteryEnv(val_points, config, stats, seed + 1000)
    val_starts = fixed_starts(
        len(val_points), config.episode_length, min(config.evaluation_episodes, 15)
    )
    online = QNetwork().to(device)
    target = QNetwork().to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    replay: deque[Transition] = deque(maxlen=config.replay_size)
    history: list[dict[str, float]] = []
    best_return = -float("inf")
    best_state = copy.deepcopy(online.state_dict())
    global_step = 0

    def greedy_policy(state: np.ndarray, _: BatteryEnv) -> int:
        with torch.inference_mode():
            tensor = torch.from_numpy(state).to(device).unsqueeze(0)
            return int(online(tensor).argmax(1).item())

    for episode in range(1, config.episodes + 1):
        state = env.reset()
        episode_return = 0.0
        done = False
        while not done:
            progress = global_step / max(config.episodes * config.episode_length, 1)
            epsilon = max(0.05, 1.0 - 0.95 * progress)
            if random.random() < epsilon:
                action = random.randrange(3)
            else:
                action = greedy_policy(state, env)
            next_state, reward, done, _ = env.step(action)
            replay.append(Transition(state, action, reward, next_state, done))
            state = next_state
            episode_return += reward
            global_step += 1

            if len(replay) >= max(config.batch_size, config.warmup_steps):
                batch = random.sample(replay, config.batch_size)
                states = torch.from_numpy(np.stack([item.state for item in batch])).to(device)
                actions = torch.tensor([item.action for item in batch], device=device)
                rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32, device=device)
                next_states = torch.from_numpy(np.stack([item.next_state for item in batch])).to(device)
                dones = torch.tensor([item.done for item in batch], dtype=torch.float32, device=device)
                q_values = online(states).gather(1, actions[:, None]).squeeze(1)
                with torch.no_grad():
                    next_actions = online(next_states).argmax(1, keepdim=True)
                    next_values = target(next_states).gather(1, next_actions).squeeze(1)
                    targets = rewards + config.gamma * (1.0 - dones) * next_values
                loss = nn.functional.smooth_l1_loss(q_values, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                optimizer.step()
                if global_step % config.target_update == 0:
                    target.load_state_dict(online.state_dict())

        row = {"episode": float(episode), "return": episode_return, "epsilon": epsilon}
        if episode % config.validation_interval == 0 or episode == config.episodes:
            validation = evaluate_policy(val_env, greedy_policy, val_starts)
            val_return = number(validation["mean_return"])
            row["validation_return"] = val_return
            print(
                f"начальное_значение={seed} эпизод={episode:03d} "
                f"вознаграждение_обучения={episode_return:.3f} "
                f"вознаграждение_валидации={val_return:.3f} эпсилон={epsilon:.3f}"
            )
            if val_return > best_return:
                best_return = val_return
                best_state = copy.deepcopy(online.state_dict())
        history.append(row)
    online.load_state_dict(best_state)
    return online, history


def bars(values: dict[str, float], title: str) -> str:
    minimum = min(values.values())
    maximum = max(values.values())
    span = max(maximum - minimum, 1e-6)
    parts: list[str] = []
    step = 620 / len(values)
    for index, (name, value) in enumerate(values.items()):
        normalized = (value - minimum) / span
        height = 50 + normalized * 120
        x = 70 + index * step + step * 0.15
        width = step * 0.7
        parts.append(
            f'<rect x="{x:.1f}" y="{220-height:.1f}" width="{width:.1f}" height="{height:.1f}" rx="4"/>'
            f'<text x="{x+width/2:.1f}" y="{213-height:.1f}" text-anchor="middle">{value:.3f}</text>'
            f'<text x="{x+width/2:.1f}" y="245" text-anchor="middle">{name}</text>'
        )
    return f'<svg viewBox="0 0 720 270"><text x="360" y="22" class="title" text-anchor="middle">{title}</text><line x1="60" y1="220" x2="700" y2="220"/>{"".join(parts)}</svg>'


def trajectory_chart(trajectory: list[dict[str, float | int]], capacity: float) -> str:
    if not trajectory:
        return ""
    points = []
    for index, row in enumerate(trajectory):
        x = 50 + index * 620 / max(len(trajectory) - 1, 1)
        y = 220 - number(row["soc"]) / capacity * 170
        points.append(f"{x:.1f},{y:.1f}")
    return f'<svg viewBox="0 0 720 260"><text x="360" y="22" class="title" text-anchor="middle">Заряд аккумулятора DQN: один тестовый эпизод</text><line x1="45" y1="220" x2="690" y2="220"/><polyline points="{" ".join(points)}" fill="none" stroke="#34d399" stroke-width="3"/></svg>'


def generate_report(
    run_dir: Path,
    config: Config,
    metrics: dict[str, dict[str, object]],
    sample_trajectory: list[dict[str, float | int]],
) -> Path:
    returns = {name: number(result["mean_return"]) for name, result in metrics.items()}
    rows = []
    for name, result in metrics.items():
        actions = cast(list[int], result["actions"])
        total_actions = max(sum(actions), 1)
        action_share = ", ".join(f"{100 * value / total_actions:.1f}%" for value in actions)
        seed_std_obj = result.get("seed_std_return")
        seed_std = "-" if seed_std_obj is None else f"{number(seed_std_obj):.4f}"
        rows.append(
            f"<tr><td>{name}</td><td>{number(result['mean_return']):.4f}</td>"
            f"<td>{number(result['std_return']):.4f}</td><td>{seed_std}</td>"
            f"<td>{number(result['mean_cost']):,.1f}</td><td>{action_share}</td></tr>"
        )
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Отчет по лабораторной работе 2: обучение с подкреплением</title><style>
body{{margin:0;background:#08121f;color:#e5edf7;font:15px/1.5 system-ui}}main{{max-width:1050px;margin:auto;padding:35px 20px}}
section{{background:#111f31;border:1px solid #263a51;border-radius:14px;padding:20px;margin:18px 0}}table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #2a3e55;text-align:right}}th:first-child,td:first-child{{text-align:left}}
svg{{width:100%;max-width:720px;background:#0b1727;border-radius:10px}}svg rect{{fill:#60a5fa}}svg line{{stroke:#789}}svg text{{fill:#dce7f5;font-size:11px}}svg .title{{font-size:15px;font-weight:700}}code{{color:#a7f3d0}}</style></head><body><main>
<h1>Лабораторная работа 2: обучение с подкреплением</h1><p>Управление аккумулятором с помощью DQN · Open Power System Data · начальных значений для обучения: {config.seeds}</p>
<section><h2>Марковский процесс принятия решений</h2><p><b>Состояние:</b> уровень заряда аккумулятора, спрос, доля возобновляемой энергии, приближенная цена, годовые синус и косинус. <b>Действия:</b> зарядка, бездействие, разрядка. <b>Награда:</b> отрицательная нормализованная стоимость энергии из сети и износ аккумулятора. <b>Завершение:</b> {config.episode_length} дневных шагов.</p></section>
<section><h2>Результаты хронологического тестирования</h2><table><thead><tr><th>Политика</th><th>Среднее вознаграждение</th><th>Стандартное отклонение эпизодов</th><th>Стандартное отклонение по начальным значениям</th><th>Средняя приближенная денежная стоимость</th><th>Доля действий [зарядка, бездействие, разрядка]</th></tr></thead><tbody>{''.join(rows)}</tbody></table>{bars(returns, 'Суммарное вознаграждение на тесте (больше - лучше)')}</section>
<section>{trajectory_chart(sample_trajectory, config.capacity)}</section>
<section><h2>Протокол</h2><p>Первые 70% дат относятся к обучающей выборке, следующие 15% к валидационной, последние 15% к тестовой. По валидации выбирается лучшая контрольная точка. Тестовые данные используются только после обучения. В DQN применяются целевые значения Double-DQN и память повторов. Базовые стратегии: случайная, постоянное бездействие без использования аккумулятора и правило с порогом цены.</p></section>
</main></body></html>"""
    output = run_dir / "report.html"
    output.write_text(html, encoding="utf-8")
    return output


def aggregate(results: list[dict[str, object]]) -> dict[str, object]:
    if not results:
        raise ValueError("At least one result is required")
    returns = [number(item["mean_return"]) for item in results]
    within_stds = [number(item["std_return"]) for item in results]
    costs = [number(item["mean_cost"]) for item in results]
    action_rows = [cast(list[int], item["actions"]) for item in results]
    actions = [sum(row[index] for row in action_rows) for index in range(3)]
    seed_std = statistics.pstdev(returns)
    episode_std = math.sqrt(statistics.mean(value**2 for value in within_stds) + seed_std**2)
    return {
        "mean_return": statistics.mean(returns),
        "std_return": episode_std,
        "seed_std_return": seed_std,
        "mean_cost": statistics.mean(costs),
        "actions": actions,
    }


def network_policy(model: QNetwork, device: torch.device) -> Policy:
    """Create a deterministic greedy policy bound to one trained network."""

    def policy(state: np.ndarray, _: BatteryEnv) -> int:
        with torch.inference_mode():
            values = model(torch.from_numpy(state).to(device).unsqueeze(0))
            return int(values.argmax(1).item())

    return policy


def run(config: Config) -> Path:
    device = select_device(config.device)
    points, train_end, val_end, stats = prepare_data(Path(config.data_path))
    train_points = points[:train_end]
    val_points = points[train_end:val_end]
    test_points = points[val_end:]
    test_starts = fixed_starts(
        len(test_points), config.episode_length, config.evaluation_episodes
    )
    root = Path(config.output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{config.run_name}"
    run_dir.mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8"
    )

    dqn_results: list[dict[str, object]] = []
    histories: dict[str, list[dict[str, float]]] = {}
    sample_trajectory: list[dict[str, float | int]] = []
    for offset in range(config.seeds):
        seed = config.seed + offset
        model, history = train_dqn(
            seed, config, train_points, val_points, stats, device
        )
        env = BatteryEnv(test_points, config, stats, seed)

        result = evaluate_policy(env, network_policy(model, device), test_starts)
        dqn_results.append(result)
        histories[str(seed)] = history
        if not sample_trajectory:
            sample_trajectory = cast(list[dict[str, float | int]], result["trajectory"])
        torch.save(model.state_dict(), run_dir / f"dqn_seed_{seed}.pt")

    baseline_env = BatteryEnv(test_points, config, stats, config.seed + 5000)
    random_rng = random.Random(config.seed + 9000)

    def random_policy(_: np.ndarray, __: BatteryEnv) -> int:
        return random_rng.randrange(3)

    def hold_policy(_: np.ndarray, __: BatteryEnv) -> int:
        return 1

    def rule_policy(_: np.ndarray, env: BatteryEnv) -> int:
        point = env.points[env.index]
        if point.price <= stats["cheap_price"] and env.soc < config.capacity * 0.9:
            return 0
        if point.price >= stats["expensive_price"] and env.soc > config.capacity * 0.1:
            return 2
        return 1

    metrics: dict[str, dict[str, object]] = {
        "no_battery": evaluate_policy(baseline_env, hold_policy, test_starts),
        "random": evaluate_policy(baseline_env, random_policy, test_starts),
        "rule_based": evaluate_policy(baseline_env, rule_policy, test_starts),
        "dqn": aggregate(dqn_results),
    }
    payload = {
        "device": str(device),
        "source": DATA_URL,
        "rows": len(points),
        "split": {"train": len(train_points), "validation": len(val_points), "test": len(test_points)},
        "metrics": metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "history.json").write_text(
        json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = generate_report(run_dir, config, metrics, sample_trajectory)
    published_root = Path(config.report_root)
    published_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_path, published_root / "latest.html")
    shutil.copy2(run_dir / "metrics.json", published_root / "latest_metrics.json")
    shutil.copy2(run_dir / "resolved_config.yaml", published_root / "latest_config.yaml")
    (run_dir / "SUCCESS").write_text("ok\n", encoding="utf-8")
    (root / "latest_run.txt").write_text(run_dir.name, encoding="utf-8")
    for name, result in metrics.items():
        print(
            f"ТЕСТ {name:>10}: вознаграждение={number(result['mean_return']):.4f} "
            f"стоимость={number(result['mean_cost']):.1f}"
        )
    print(f"Отчет: {run_dir / 'report.html'}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
